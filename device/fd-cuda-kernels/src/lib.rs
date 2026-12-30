#![no_std]
#[cfg(test)]
extern crate std;

pub mod abi;
mod ad4;
mod ad4_abi;
mod neighbor_abi;
mod shortlist;
mod population;
mod population_accepted;
mod population_bank_device;
mod population_csa;
mod population_csa_moves;
mod population_lga;
mod population_lga_geometry;
mod population_lga_moves;
mod population_lga_prepare;
mod population_lga_settle;
mod population_lga_update;
mod population_lga_update_device;
mod population_lga_value;
mod population_prepare;
mod population_rng;
mod population_settle;
mod population_solve;
mod population_work;
#[cfg(not(test))]
mod vina127;
#[cfg(not(test))]
mod vina127_abi;

use abi::{
    FD_ACCEPTOR, FD_DONOR, FD_GRID_BUILD_TILE, FD_HYDROPHOBIC, FD_PAIR_NONFINITE, FD_PAIR_OK,
    FD_PAIR_SINGULAR, FD_PROFILE_VINARDO, FD_XS_FLAGS, FD_XS_RADIUS, FdAtomSiteF32,
    FdGridHeaderF32, FdIntraPairU32, FdLigandAtomTemplateF32, FdLocalOptAtomF32,
    FdLocalOptConfigF32, FdLocalOptSummaryF32, FdMcChainStateF32, FdMcConfigF32, FdPairEvalOutF32,
    FdPoseEnergyGradOutF32, FdRaggedLocalOptPoseU32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
    FdVinaWeightsF32,
};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::shared::{DynamicSharedArray, SharedArray};
use cuda_device::{float, kernel, thread, warp};

#[cfg(not(test))]
use cuda_device::float as scoring_float;

// CUDA intrinsics cannot execute in host tests. These equivalents exercise
// the shared scoring formula without asserting PTX transcendental bit parity.
#[cfg(test)]
mod scoring_float {
    pub fn fma_rn_f32(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    pub fn sqrt_rn_f32(value: f32) -> f32 {
        value.sqrt()
    }

    pub fn ex2_approx_f32(value: f32) -> f32 {
        value.exp2()
    }
}

#[inline(always)]
fn exp_f32_ptx(x: f32) -> f32 {
    const LOG2_E_HI: f32 = f32::from_bits(0x3fb8_aa3b);
    const LOG2_E_LO: f32 = f32::from_bits(0x32a5_7060);
    const ROUND_BIAS: f32 = 12_582_912.0_f32;
    let kf_raw = scoring_float::fma_rn_f32(x, LOG2_E_HI, ROUND_BIAS) - ROUND_BIAS;
    let kf_lo = if kf_raw > -126.0_f32 {
        kf_raw
    } else {
        -126.0_f32
    };
    let kf = if kf_lo < 127.0_f32 { kf_lo } else { 127.0_f32 };
    let hi_rem = scoring_float::fma_rn_f32(x, LOG2_E_HI, -kf);
    let frac = scoring_float::fma_rn_f32(x, LOG2_E_LO, hi_rem);
    let m = scoring_float::ex2_approx_f32(frac);
    let scale = f32::from_bits(((127 + kf as i32) as u32) << 23);
    let res = m * scale;
    if x.is_nan() { x } else { res }
}

#[inline(always)]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
fn vinardo_energy_derivative<const GRADIENT: bool>(
    d: f32,
    d2: f32,
    hydrophobic: bool,
    hbond: bool,
    w: FdVinaWeightsF32,
) -> (f32, f32) {
    let g1 = exp_f32_ptx(-1.5625 * d2);
    let mut e = w.gauss1 * g1;
    let mut deriv = if GRADIENT {
        w.gauss1 * (-3.125 * d * g1)
    } else {
        0.0
    };
    if d < 0.0 {
        e += w.repulsion * d2;
        if GRADIENT {
            deriv += w.repulsion * 2.0 * d;
        }
    }
    if hydrophobic {
        if d <= 0.0 {
            e += w.hydrophobic;
        } else if d < 2.5 {
            e += w.hydrophobic * ((2.5 - d) / 2.5);
            if GRADIENT {
                deriv -= w.hydrophobic / 2.5;
            }
        }
    }
    if hbond {
        if d <= -0.6 {
            e += w.hydrogen_bond;
        } else if d < 0.0 {
            e += w.hydrogen_bond * (-d / 0.6);
            if GRADIENT {
                deriv -= w.hydrogen_bond / 0.6;
            }
        }
    }
    (e, deriv)
}

#[inline(always)]
fn eval_pair_core(
    profile_id: u32,
    x: f32,
    y: f32,
    z: f32,
    radius_a: f32,
    radius_b: f32,
    flags_a: u32,
    flags_b: u32,
    w: FdVinaWeightsF32,
) -> FdPairEvalOutF32 {
    let mut result = FdPairEvalOutF32 {
        energy: 0.0,
        grad_x: 0.0,
        grad_y: 0.0,
        grad_z: 0.0,
        status: FD_PAIR_OK,
        _pad: 0,
    };

    let d2 = x * x + y * y + z * z;
    let r = float::sqrt_rn_f32(d2);

    if !d2.is_finite() || !r.is_finite() {
        result.status = FD_PAIR_NONFINITE;
        return result;
    }
    if r == 0.0 {
        result.status = FD_PAIR_SINGULAR;
        return result;
    }
    if r >= w.cutoff {
        return result;
    }

    let d = r - radius_a - radius_b;
    let q = d - 3.0;
    let d_sq = d * d;
    let q_sq = q * q;
    if !d.is_finite() || !q.is_finite() || !d_sq.is_finite() || !q_sq.is_finite() {
        result.status = FD_PAIR_NONFINITE;
        return result;
    }

    let hydrophobic = (flags_a & flags_b & FD_HYDROPHOBIC) != 0;
    let hbond = ((flags_a & FD_DONOR) != 0 && (flags_b & FD_ACCEPTOR) != 0)
        || ((flags_b & FD_DONOR) != 0 && (flags_a & FD_ACCEPTOR) != 0);
    let (energy, derivative) = if profile_id == FD_PROFILE_VINARDO {
        vinardo_energy_derivative::<true>(d, d_sq, hydrophobic, hbond, w)
    } else {
        let g1 = exp_f32_ptx(-4.0 * d_sq);
        let g2 = exp_f32_ptx(-0.25 * q_sq);
        let mut energy = w.gauss1 * g1 + w.gauss2 * g2;
        let mut derivative = w.gauss1 * (-8.0 * d * g1) + w.gauss2 * (-0.5 * q * g2);

        if d < 0.0 {
            energy += w.repulsion * d_sq;
            derivative += w.repulsion * 2.0 * d;
        }
        if hydrophobic {
            if d <= 0.5 {
                energy += w.hydrophobic;
            } else if d < 1.5 {
                energy += w.hydrophobic * (1.5 - d);
                derivative -= w.hydrophobic;
            }
        }
        if hbond {
            if d <= -0.7 {
                energy += w.hydrogen_bond;
            } else if d < 0.0 {
                energy += w.hydrogen_bond * (-d / 0.7);
                derivative -= w.hydrogen_bond / 0.7;
            }
        }
        (energy, derivative)
    };

    result.energy = energy;
    result.grad_x = (x / r) * derivative;
    result.grad_y = (y / r) * derivative;
    result.grad_z = (z / r) * derivative;

    if !energy.is_finite()
        || !derivative.is_finite()
        || !result.grad_x.is_finite()
        || !result.grad_y.is_finite()
        || !result.grad_z.is_finite()
    {
        return FdPairEvalOutF32 {
            energy: 0.0,
            grad_x: 0.0,
            grad_y: 0.0,
            grad_z: 0.0,
            status: FD_PAIR_NONFINITE,
            _pad: 0,
        };
    }

    result
}

/// Evaluate prepared atom pairs using the Vina pair-potential equations and
/// caller-supplied `weights` (default Vina or custom weights).
///
/// # Safety
/// `left`, `right`, and `out` must point to disjoint device allocations of at
/// least `count` elements; `weights` must point to one device `FdVinaWeightsF32`.
#[kernel]
pub unsafe fn fd_vina_pair_batch_f32(
    left: *const FdAtomSiteF32,
    right: *const FdAtomSiteF32,
    weights: *const FdVinaWeightsF32,
    out: *mut FdPairEvalOutF32,
    count: u32,
) {
    let i = thread::index_1d().get();
    if i >= count as usize {
        return;
    }

    let a = unsafe { *left.add(i) };
    let b = unsafe { *right.add(i) };
    let w = unsafe { *weights };
    let result = eval_pair_core(
        abi::FD_PROFILE_VINA,
        a.x - b.x,
        a.y - b.y,
        a.z - b.z,
        a.radius,
        b.radius,
        a.flags,
        b.flags,
        w,
    );
    unsafe { *out.add(i) = result };
}

/// Sum all receptor/ligand terms for unchanged coordinates, without a lattice.
/// Each 128-thread block owns one pose and traverses the receptor in tiles.
///
/// # Safety
/// All input spans must match the validated config and pose count. The output
/// contains one disjoint record per pose and the launch uses 128 threads.
#[kernel]
pub unsafe fn fd_direct_pose_energy_f32(
    receptor: *const FdAtomSiteF32,
    atoms: *const FdLigandAtomTemplateF32,
    pairs: *const FdIntraPairU32,
    coords: *const FdVec3F32,
    weights: *const FdVinaWeightsF32,
    config: *const abi::FdDirectConfig,
    out: *mut FdPoseEnergyGradOutF32,
    num_poses: u32,
) {
    let pose = thread::blockIdx_x() as usize;
    if pose >= num_poses as usize {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let c = unsafe { *config };
    let w = unsafe { *weights };
    let xyz = unsafe { coords.add(pose * c.atoms as usize) };
    let mut inter = 0.0;
    let mut intra = 0.0;
    let mut penalty = 0.0;
    let mut status = FD_PAIR_OK;
    let mut i = 0usize;
    while i < c.atoms as usize {
        let a = unsafe { *atoms.add(i) };
        let p = unsafe { *xyz.add(i) };
        let mut j = lane;
        while j < c.receptors as usize {
            let b = unsafe { *receptor.add(j) };
            let v = eval_pair_core(
                c.profile,
                p.x - b.x,
                p.y - b.y,
                p.z - b.z,
                a.radius,
                b.radius,
                a.flags,
                b.flags,
                w,
            );
            inter += v.energy;
            status |= v.status;
            j += 128;
        }
        if i % 128 == lane {
            let dx = p.x - clamp_f32(p.x, c.low[0], c.high[0]);
            let dy = p.y - clamp_f32(p.y, c.low[1], c.high[1]);
            let dz = p.z - clamp_f32(p.z, c.low[2], c.high[2]);
            penalty += 0.5 * c.stiffness * (dx * dx + dy * dy + dz * dz);
        }
        i += 1;
    }
    let mut j = lane;
    while j < c.pairs as usize {
        let pair = unsafe { *pairs.add(j) };
        let left = pair.atom_a as usize;
        let right = pair.atom_b as usize;
        let a = unsafe { *atoms.add(left) };
        let b = unsafe { *atoms.add(right) };
        let p = unsafe { *xyz.add(left) };
        let q = unsafe { *xyz.add(right) };
        let v = eval_pair_core(
            c.profile,
            p.x - q.x,
            p.y - q.y,
            p.z - q.z,
            a.radius,
            b.radius,
            a.flags,
            b.flags,
            w,
        );
        intra += v.energy;
        status |= v.status;
        j += 128;
    }
    inter = local_opt::group_reduce::<true, false>(inter);
    intra = local_opt::group_reduce::<true, false>(intra);
    penalty = local_opt::group_reduce::<true, false>(penalty);
    let singular = local_opt::group_any::<true>((status & FD_PAIR_SINGULAR) != 0);
    let nonfinite = local_opt::group_any::<true>((status & FD_PAIR_NONFINITE) != 0);
    if lane == 0 {
        unsafe {
            *out.add(pose) = FdPoseEnergyGradOutF32 {
                inter_energy: inter,
                intra_energy: intra,
                box_penalty: penalty,
                total_energy: inter + intra + penalty,
                status: u32::from(singular) * FD_PAIR_SINGULAR
                    | u32::from(nonfinite) * FD_PAIR_NONFINITE,
            }
        };
    }
}

/// Sample the original search box instead of extrapolating into unused
/// lattice padding. Keep the derivative on the face itself. Penalty and
/// feasibility still use the unprojected atom position.
#[inline(always)]
fn sample_axis<const GRADIENT: bool>(
    x: f32,
    origin: f32,
    spacing: f32,
    n: u32,
    lo: f32,
    hi: f32,
    project: bool,
) -> (u32, f32, f32) {
    let point = if project { clamp_f32(x, lo, hi) } else { x };
    let (i, f, d) = grid_axis::<GRADIENT>(point, origin, spacing, n);
    (
        i,
        f,
        if project && (x < lo || x > hi) {
            0.0
        } else {
            d
        },
    )
}

/// Cell selection retains the interior one-sided derivative at both endpoints.
#[inline(always)]
fn grid_axis<const GRADIENT: bool>(x: f32, origin: f32, h: f32, n: u32) -> (u32, f32, f32) {
    let top = (n - 1) as f32;
    let upper = scoring_float::fma_rn_f32(h, top, origin);
    let scale = if !GRADIENT || x < origin || x > upper {
        0.0
    } else {
        1.0 / h
    };
    let raw_u = (x - origin) / h;
    let u = if raw_u > 0.0 { raw_u } else { 0.0 };
    if x >= upper || u >= top {
        (n - 2, 1.0, scale)
    } else {
        let i = u as u32;
        (i, u - (i as f32), scale)
    }
}

#[inline(always)]
unsafe fn atom_grid_eval(
    grid: *const f32,
    h: FdGridHeaderF32,
    a: FdLigandAtomTemplateF32,
    p: FdVec3F32,
) -> (f32, f32, FdVec3F32) {
    let (ix, x, sx) = sample_axis::<true>(
        p.x,
        h.origin_x,
        h.spacing,
        h.nx,
        h.box_min_x,
        h.box_max_x,
        h.projects_to_box(),
    );
    let (iy, y, sy) = sample_axis::<true>(
        p.y,
        h.origin_y,
        h.spacing,
        h.ny,
        h.box_min_y,
        h.box_max_y,
        h.projects_to_box(),
    );
    let (iz, z, sz) = sample_axis::<true>(
        p.z,
        h.origin_z,
        h.spacing,
        h.nz,
        h.box_min_z,
        h.box_max_z,
        h.projects_to_box(),
    );

    let mut e = 0.0_f32;
    let mut gx = 0.0_f32;
    let mut gy = 0.0_f32;
    let mut gz = 0.0_f32;

    let type_z_base = (a.type_id as usize) * (h.nz as usize);
    let ny = h.ny as usize;
    let nx = h.nx as usize;

    let mut dz = 0u32;
    while dz < 2 {
        let wz = if dz != 0 { z } else { 1.0 - z };
        let d_z = if dz != 0 { 1.0 } else { -1.0 };
        let z_off = (type_z_base + (iz + dz) as usize) * ny;
        let mut dy = 0u32;
        while dy < 2 {
            let wy = if dy != 0 { y } else { 1.0 - y };
            let d_y = if dy != 0 { 1.0 } else { -1.0 };
            let y_off = (z_off + (iy + dy) as usize) * nx + (ix as usize);
            let mut dx = 0u32;
            while dx < 2 {
                let value = unsafe { *grid.add(y_off + dx as usize) };
                let wx = if dx != 0 { x } else { 1.0 - x };
                let d_x = if dx != 0 { 1.0 } else { -1.0 };
                e += value * wx * wy * wz;
                gx += value * d_x * wy * wz * sx;
                gy += value * wx * d_y * wz * sy;
                gz += value * wx * wy * d_z * sz;
                dx += 1;
            }
            dy += 1;
        }
        dz += 1;
    }

    let bx = p.x - clamp_f32(p.x, h.box_min_x, h.box_max_x);
    let by = p.y - clamp_f32(p.y, h.box_min_y, h.box_max_y);
    let bz = p.z - clamp_f32(p.z, h.box_min_z, h.box_max_z);
    let k = h.penalty_stiffness;
    if k > 0.0 {
        let px = k * bx;
        let py = k * by;
        let pz = k * bz;
        let penalty = 0.5 * (px * bx + py * by + pz * bz);
        (
            e,
            penalty,
            FdVec3F32 {
                x: gx + px,
                y: gy + py,
                z: gz + pz,
                _pad: 0.0,
            },
        )
    } else {
        (
            e,
            0.0,
            FdVec3F32 {
                x: gx,
                y: gy,
                z: gz,
                _pad: 0.0,
            },
        )
    }
}

#[inline(always)]
unsafe fn atomic_add_vec3(dst: *mut FdVec3F32, gx: f32, gy: f32, gz: f32) {
    // SAFETY: `dst` is a valid device pointer to `FdVec3F32` (4-byte aligned f32 fields).
    unsafe {
        let px = core::ptr::addr_of_mut!((*dst).x);
        let py = core::ptr::addr_of_mut!((*dst).y);
        let pz = core::ptr::addr_of_mut!((*dst).z);
        DeviceAtomicF32::from_ptr(px).fetch_add(gx, AtomicOrdering::Relaxed);
        DeviceAtomicF32::from_ptr(py).fetch_add(gy, AtomicOrdering::Relaxed);
        DeviceAtomicF32::from_ptr(pz).fetch_add(gz, AtomicOrdering::Relaxed);
    }
}

/// Evaluate pose-major coordinates against a `[type][z][y][x]` Vina grid using
/// one thread per pose (`GridKernelMapping::ThreadPerPose`).
///
/// # Safety
/// All pointers must reference valid, disjoint device allocations sized per
/// `kernels/fd_cuda_abi.h`.
#[kernel]
pub unsafe fn fd_vina_grid_pose_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLigandAtomTemplateF32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    pose_coords: *const FdVec3F32,
    out: *mut FdPoseEnergyGradOutF32,
    out_atom_grads: *mut FdVec3F32,
    num_atoms: u32,
    num_pairs: u32,
    num_poses: u32,
    profile_id: u32,
) {
    unsafe {
        grid_pose_thread::<false>(
            thread::index_1d().get(),
            grid,
            header,
            atoms,
            pairs,
            weights,
            pose_coords,
            out,
            out_atom_grads,
            num_atoms,
            num_pairs,
            num_poses,
            profile_id,
            core::ptr::null(),
            core::ptr::null(),
        )
    }
}

/// Evaluate a fixed Vina steric Hamiltonian per pose. Only the weighted
/// intermolecular repulsion lattice is rescaled.
///
/// # Safety
/// The first 12 arguments follow the thread-per-pose ABI. The last two
/// pointers hold a second lattice of identical extent and one checked f32
/// lambda per pose. Both are immutable for the duration of the launch.
#[kernel]
pub unsafe fn fd_vina_steric_grid_pose_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLigandAtomTemplateF32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    pose_coords: *const FdVec3F32,
    out: *mut FdPoseEnergyGradOutF32,
    out_atom_grads: *mut FdVec3F32,
    num_atoms: u32,
    num_pairs: u32,
    num_poses: u32,
    profile_id: u32,
    repulsion: *const f32,
    lambdas: *const f32,
) {
    unsafe {
        grid_pose_thread::<true>(
            thread::index_1d().get(),
            grid,
            header,
            atoms,
            pairs,
            weights,
            pose_coords,
            out,
            out_atom_grads,
            num_atoms,
            num_pairs,
            num_poses,
            profile_id,
            repulsion,
            lambdas,
        )
    }
}

#[inline(always)]
unsafe fn grid_pose_thread<const STERIC: bool>(
    pose: usize,
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLigandAtomTemplateF32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    pose_coords: *const FdVec3F32,
    out: *mut FdPoseEnergyGradOutF32,
    out_atom_grads: *mut FdVec3F32,
    num_atoms: u32,
    num_pairs: u32,
    num_poses: u32,
    profile_id: u32,
    repulsion: *const f32,
    lambdas: *const f32,
) {
    if pose >= num_poses as usize {
        return;
    }

    let h = unsafe { *header };
    let w = unsafe { *weights };
    let factor = if STERIC {
        unsafe { *lambdas.add(pose) - 1.0 }
    } else {
        0.0
    };
    let mut rep_header = h;
    rep_header.penalty_stiffness = 0.0;
    let mut rep = 0.0_f32;
    let base = pose * (num_atoms as usize);
    let mut inter = 0.0_f32;
    let mut intra = 0.0_f32;
    let mut penalty = 0.0_f32;
    let mut status = FD_PAIR_OK;

    let mut i = 0usize;
    while i < num_atoms as usize {
        let a = unsafe { *atoms.add(i) };
        let coord = unsafe { *pose_coords.add(base + i) };
        let (e, p, mut grad) = unsafe { atom_grid_eval(grid, h, a, coord) };
        if STERIC && factor != 0.0 {
            let (r, _, g) = unsafe { atom_grid_eval(repulsion, rep_header, a, coord) };
            rep += r;
            grad.x += factor * g.x;
            grad.y += factor * g.y;
            grad.z += factor * g.z;
        }
        inter += e;
        penalty += p;
        unsafe { *out_atom_grads.add(base + i) = grad };
        i += 1;
    }
    if STERIC && factor != 0.0 {
        inter += factor * rep;
    }

    let mut p_idx = 0usize;
    while p_idx < num_pairs as usize {
        let pair = unsafe { *pairs.add(p_idx) };
        let a_idx = pair.atom_a as usize;
        let b_idx = pair.atom_b as usize;
        let left = base + a_idx;
        let right = base + b_idx;
        let ta = unsafe { *atoms.add(a_idx) };
        let tb = unsafe { *atoms.add(b_idx) };
        let pa = unsafe { *pose_coords.add(left) };
        let pb = unsafe { *pose_coords.add(right) };
        let v = eval_pair_core(
            profile_id,
            pa.x - pb.x,
            pa.y - pb.y,
            pa.z - pb.z,
            ta.radius,
            tb.radius,
            ta.flags,
            tb.flags,
            w,
        );
        intra += v.energy;
        status |= v.status;
        unsafe {
            let ga = out_atom_grads.add(left);
            let gb = out_atom_grads.add(right);
            (*ga).x += v.grad_x;
            (*ga).y += v.grad_y;
            (*ga).z += v.grad_z;
            (*gb).x -= v.grad_x;
            (*gb).y -= v.grad_y;
            (*gb).z -= v.grad_z;
        }
        p_idx += 1;
    }

    unsafe {
        *out.add(pose) = FdPoseEnergyGradOutF32 {
            inter_energy: inter,
            intra_energy: intra,
            box_penalty: penalty,
            total_energy: inter + intra + penalty,
            status,
        };
    }
}

macro_rules! cooperative_grid_entry {
    ($name:ident, $block:literal) => {
        /// Evaluate pose-major coordinates in groups of 32 or 128 threads.
        /// # Safety
        /// Launch 128 threads per CTA with checked grid, pair and pose spans.
        #[kernel]
        pub unsafe fn $name(
            grid: *const f32,
            header: *const FdGridHeaderF32,
            atoms: *const FdLigandAtomTemplateF32,
            pairs: *const FdIntraPairU32,
            weights: *const FdVinaWeightsF32,
            pose_coords: *const FdVec3F32,
            out: *mut FdPoseEnergyGradOutF32,
            out_atom_grads: *mut FdVec3F32,
            num_atoms: u32,
            num_pairs: u32,
            num_poses: u32,
            profile_id: u32,
        ) {
            let lane = if $block {
                thread::threadIdx_x()
            } else {
                warp::lane_id()
            };
            let pose = if $block {
                thread::blockIdx_x() as usize
            } else {
                (thread::blockIdx_x() as usize) * 4 + warp::warp_id() as usize
            };
            if pose >= num_poses as usize {
                return;
            }

            let h = unsafe { *header };
            let w = unsafe { *weights };
            let base = pose * (num_atoms as usize);
            let mut inter = 0.0_f32;
            let mut intra = 0.0_f32;
            let mut penalty = 0.0_f32;
            let mut status = FD_PAIR_OK;

            let mut i = lane as usize;
            while i < num_atoms as usize {
                let a = unsafe { *atoms.add(i) };
                let coord = unsafe { *pose_coords.add(base + i) };
                let (e, p, grad) = unsafe { atom_grid_eval(grid, h, a, coord) };
                inter += e;
                penalty += p;
                unsafe { *out_atom_grads.add(base + i) = grad };
                i += if $block { 128 } else { 32 };
            }

            // Finish initializing every atom gradient before any pair adds to it.
            if $block {
                thread::sync_threads();
            } else {
                warp::sync_mask(u32::MAX);
            }

            let mut p_idx = lane as usize;
            while p_idx < num_pairs as usize {
                let pair = unsafe { *pairs.add(p_idx) };
                let a_idx = pair.atom_a as usize;
                let b_idx = pair.atom_b as usize;
                let left = base + a_idx;
                let right = base + b_idx;
                let ta = unsafe { *atoms.add(a_idx) };
                let tb = unsafe { *atoms.add(b_idx) };
                let pa = unsafe { *pose_coords.add(left) };
                let pb = unsafe { *pose_coords.add(right) };
                let v = eval_pair_core(
                    profile_id,
                    pa.x - pb.x,
                    pa.y - pb.y,
                    pa.z - pb.z,
                    ta.radius,
                    tb.radius,
                    ta.flags,
                    tb.flags,
                    w,
                );
                intra += v.energy;
                status |= v.status;
                unsafe {
                    atomic_add_vec3(out_atom_grads.add(left), v.grad_x, v.grad_y, v.grad_z);
                    atomic_add_vec3(out_atom_grads.add(right), -v.grad_x, -v.grad_y, -v.grad_z);
                }
                p_idx += if $block { 128 } else { 32 };
            }

            inter = local_opt::group_reduce::<$block, false>(inter);
            intra = local_opt::group_reduce::<$block, false>(intra);
            penalty = local_opt::group_reduce::<$block, false>(penalty);
            // Both status bits are preserved if different pair subsets fail.
            let singular = local_opt::group_any::<$block>((status & FD_PAIR_SINGULAR) != 0);
            let nonfinite = local_opt::group_any::<$block>((status & FD_PAIR_NONFINITE) != 0);
            status = if singular { FD_PAIR_SINGULAR } else { 0 }
                | if nonfinite { FD_PAIR_NONFINITE } else { 0 };
            if lane == 0 {
                unsafe {
                    *out.add(pose) = FdPoseEnergyGradOutF32 {
                        inter_energy: inter,
                        intra_energy: intra,
                        box_penalty: penalty,
                        total_energy: inter + intra + penalty,
                        status,
                    };
                }
            }
        }
    };
}
cooperative_grid_entry!(fd_vina_grid_pose_warp_f32, false);
cooperative_grid_entry!(fd_vina_grid_pose_block_f32, true);

/// Accurate `#![no_std]` `exp(x)` for non-positive `f64` arguments (`x <= 0`).
#[inline(always)]
fn exp_neg_f64(x: f64) -> f64 {
    if x <= -745.1332191019412_f64 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    const LOG2_E: f64 = 1.4426950408889634_f64;
    let ln2_hi = f64::from_bits(0x3fe6_2e42_fee0_0000);
    let ln2_lo = f64::from_bits(0x3dea_39ef_3579_3c76);

    let k = (x * LOG2_E - 0.5) as i32;
    if k < -1074 {
        return 0.0;
    }
    let kf = k as f64;
    let r = (x - kf * ln2_hi) - kf * ln2_lo;

    let mut p = 1.0_f64 / 479_001_600.0_f64;
    p = p * r + (1.0_f64 / 39_916_800.0_f64);
    p = p * r + (1.0_f64 / 3_628_800.0_f64);
    p = p * r + (1.0_f64 / 362_880.0_f64);
    p = p * r + (1.0_f64 / 40_320.0_f64);
    p = p * r + (1.0_f64 / 5_040.0_f64);
    p = p * r + (1.0_f64 / 720.0_f64);
    p = p * r + (1.0_f64 / 120.0_f64);
    p = p * r + (1.0_f64 / 24.0_f64);
    p = p * r + (1.0_f64 / 6.0_f64);
    p = p * r + 0.5_f64;
    p = p * r + 1.0_f64;
    p = p * r + 1.0_f64;

    if k >= -1022 {
        p * f64::from_bits(((1023 + k) as u64) << 52)
    } else {
        let scale_a = f64::from_bits(((1023 + k + 512) as u64) << 52);
        let scale_b = f64::from_bits(((1023 - 512) as u64) << 52);
        (p * scale_a) * scale_b
    }
}

#[inline(always)]
fn ramp_f64(x: f64, full: f64, zero: f64) -> f64 {
    if x <= full {
        1.0
    } else if x >= zero {
        0.0
    } else {
        (zero - x) / (zero - full)
    }
}

#[inline(always)]
fn pair_energy_f64(profile: u32, d: f64, fa: u32, fb: u32, w: FdVinaWeightsF32) -> f64 {
    let hydrophobic = (fa & fb & FD_HYDROPHOBIC) != 0;
    let hbond = ((fa & FD_DONOR) != 0 && (fb & FD_ACCEPTOR) != 0)
        || ((fb & FD_DONOR) != 0 && (fa & FD_ACCEPTOR) != 0);
    let mut e = if profile == FD_PROFILE_VINARDO {
        let x = d / 0.8_f64;
        let mut val = f64::from(w.gauss1) * exp_neg_f64(-x * x);
        if hydrophobic {
            val += f64::from(w.hydrophobic) * ramp_f64(d, 0.0, 2.5);
        }
        if hbond {
            val += f64::from(w.hydrogen_bond) * ramp_f64(d, -0.6, 0.0);
        }
        val
    } else {
        let x1 = d / 0.5_f64;
        let x2 = (d - 3.0_f64) / 2.0_f64;
        let mut val = f64::from(w.gauss1) * exp_neg_f64(-x1 * x1)
            + f64::from(w.gauss2) * exp_neg_f64(-x2 * x2);
        if hydrophobic {
            val += f64::from(w.hydrophobic) * ramp_f64(d, 0.5, 1.5);
        }
        if hbond {
            val += f64::from(w.hydrogen_bond) * ramp_f64(d, -0.7, 0.0);
        }
        val
    };
    if d < 0.0 {
        e += f64::from(w.repulsion) * d * d;
    }
    e
}

#[inline(always)]
unsafe fn build_grid_core(
    num_receptor_atoms: u32,
    receptor_atoms: *const FdAtomSiteF32,
    header: FdGridHeaderF32,
    weights: FdVinaWeightsF32,
    profile_id: u32,
    out_grid_values: *mut f32,
    out_nonfinite_flag: *mut u32,
) {
    static mut TILE_X: SharedArray<f64, FD_GRID_BUILD_TILE> = SharedArray::UNINIT;
    static mut TILE_Y: SharedArray<f64, FD_GRID_BUILD_TILE> = SharedArray::UNINIT;
    static mut TILE_Z: SharedArray<f64, FD_GRID_BUILD_TILE> = SharedArray::UNINIT;
    static mut TILE_R: SharedArray<f64, FD_GRID_BUILD_TILE> = SharedArray::UNINIT;
    static mut TILE_F: SharedArray<u32, FD_GRID_BUILD_TILE> = SharedArray::UNINIT;

    let node_count = (header.nx as u64) * (header.ny as u64) * (header.nz as u64);
    let node = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64)
        + (thread::threadIdx_x() as u64);
    let type_id = thread::blockIdx_y();
    let profile = if profile_id == FD_PROFILE_VINARDO {
        1u32
    } else {
        0u32
    };
    let active = node < node_count && type_id < header.num_types && type_id < 19;

    let nx64 = header.nx as u64;
    let ny64 = header.ny as u64;
    let ix = if active { node % nx64 } else { 0 };
    let iy = if active { (node / nx64) % ny64 } else { 0 };
    let iz = if active { node / (nx64 * ny64) } else { 0 };

    let h = f64::from(header.spacing);
    let px = f64::from(header.origin_x) + (ix as f64) * h;
    let py = f64::from(header.origin_y) + (iy as f64) * h;
    let pz = f64::from(header.origin_z) + (iz as f64) * h;
    let cutoff = f64::from(weights.cutoff);
    let cutoff2_pad = cutoff * cutoff + 1e-9_f64;
    let probe_idx = if active { type_id as usize } else { 0 };
    let probe_radius = FD_XS_RADIUS[profile as usize][probe_idx];
    let probe_flags = FD_XS_FLAGS[probe_idx];

    let tid = thread::threadIdx_x() as usize;
    let mut sum = 0.0_f64;
    let mut base = 0u32;
    while base < num_receptor_atoms {
        let rem = num_receptor_atoms - base;
        let count = if rem < (FD_GRID_BUILD_TILE as u32) {
            rem
        } else {
            FD_GRID_BUILD_TILE as u32
        };
        thread::sync_threads();
        if (tid as u32) < count {
            let a = unsafe { *receptor_atoms.add((base as usize) + tid) };
            unsafe {
                TILE_X[tid] = f64::from(a.x);
                TILE_Y[tid] = f64::from(a.y);
                TILE_Z[tid] = f64::from(a.z);
                TILE_R[tid] = f64::from(a.radius);
                TILE_F[tid] = a.flags;
            }
        }
        thread::sync_threads();
        if active {
            let mut i = 0usize;
            while i < (count as usize) {
                let (dx, dy, dz, tr, tf) = unsafe {
                    (
                        px - TILE_X[i],
                        py - TILE_Y[i],
                        pz - TILE_Z[i],
                        TILE_R[i],
                        TILE_F[i],
                    )
                };
                let r2 = dx * dx + dy * dy + dz * dz;
                if !cutoff2_pad.is_finite() || r2 < cutoff2_pad {
                    let r = float::sqrt_rn_f64(r2);
                    if r < cutoff {
                        let d = r - probe_radius - tr;
                        sum += pair_energy_f64(profile, d, probe_flags, tf, weights);
                    }
                }
                i += 1;
            }
        }
        base += FD_GRID_BUILD_TILE as u32;
    }

    if active {
        let val = sum as f32;
        if !val.is_finite() && !out_nonfinite_flag.is_null() {
            unsafe {
                DeviceAtomicU32::from_ptr(out_nonfinite_flag).store(1, AtomicOrdering::Relaxed);
            }
        }
        let out_idx = ((type_id as u64) * node_count + node) as usize;
        unsafe { *out_grid_values.add(out_idx) = val };
    }
}

/// Build `[num_types][nz][ny][nx]` FP32 receptor grid values in device memory
/// for scoring profile `0` (Vina) or `1` (Vinardo), accumulating in FP64.
///
/// # Safety
/// Must be launched with `blockDim.x == 128`, `gridDim.y == header.num_types <= 19`.
/// `receptor_atoms` must hold at least `num_receptor_atoms.max(1)` elements, and
/// `out_grid_values` must hold `num_types * nx * ny * nz` elements.
#[kernel]
pub unsafe fn fd_vina_build_grid_f32(
    num_receptor_atoms: u32,
    receptor_atoms: *const FdAtomSiteF32,
    header: FdGridHeaderF32,
    weights: FdVinaWeightsF32,
    profile_id: u32,
    out_grid_values: *mut f32,
) {
    unsafe {
        build_grid_core(
            num_receptor_atoms,
            receptor_atoms,
            header,
            weights,
            profile_id,
            out_grid_values,
            core::ptr::null_mut(),
        );
    }
}

/// Build `[num_types][nz][ny][nx]` FP32 receptor grid values in device memory and
/// record any non-finite output via a 4-byte device atomic flag (`0 -> 1`).
///
/// # Safety
/// Same requirements as [`fd_vina_build_grid_f32`], plus `out_nonfinite_flag`
/// must point to a valid 4-byte aligned `u32` initialized to `0` on the device.
#[kernel]
pub unsafe fn fd_vina_build_grid_checked_f32(
    num_receptor_atoms: u32,
    receptor_atoms: *const FdAtomSiteF32,
    header: FdGridHeaderF32,
    weights: FdVinaWeightsF32,
    profile_id: u32,
    out_grid_values: *mut f32,
    out_nonfinite_flag: *mut u32,
) {
    unsafe {
        build_grid_core(
            num_receptor_atoms,
            receptor_atoms,
            header,
            weights,
            profile_id,
            out_grid_values,
            out_nonfinite_flag,
        );
    }
}

/// OPT-00: dense inverse-Hessian BFGS with Armijo backtracking, one pose per thread.
///
/// # Safety
/// Parameter buffers and workspace strides must satisfy `kernels/fd_cuda_abi.h`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_local_opt_bfgs_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdLocalOptConfigF32,
    in_trans: *const FdVec3F32,
    in_quat: *const FdVec4F32,
    in_torsions: *const f32,
    out_trans: *mut FdVec3F32,
    out_quat: *mut FdVec4F32,
    out_torsions: *mut f32,
    out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    num_poses: u32,
) {
    let pose = thread::index_1d().get();
    if pose >= num_poses as usize {
        return;
    }
    unsafe {
        local_opt::run_bfgs_thread(
            pose,
            grid,
            header,
            atoms,
            joints,
            moving_atoms,
            pairs,
            weights,
            config,
            in_trans,
            in_quat,
            in_torsions,
            out_trans,
            out_quat,
            out_torsions,
            out_summary,
            work_coords,
            work_atom_grads,
            work_vecs,
            work_hessian,
            num_atoms,
            num_torsions,
            num_pairs,
        );
    }
}

/// OPT-00 BFGS for packed ligands with one thread per explicit input pose.
///
/// # Safety
/// The caller must validate OPT-00 compatibility, the shared grid and weights,
/// and all counts, element spans, and config indices before launch. Mutable
/// spans must be disjoint across poses, with workspace sizes satisfying the
/// thread BFGS contract in `kernels/fd_cuda_abi.h`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_local_opt_ragged_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    configs: *const FdLocalOptConfigF32,
    in_trans: *const FdVec3F32,
    in_quat: *const FdVec4F32,
    in_torsions: *const f32,
    out_trans: *mut FdVec3F32,
    out_quat: *mut FdVec4F32,
    out_torsions: *mut f32,
    out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    poses: *const FdRaggedLocalOptPoseU32,
    num_poses: u32,
) {
    let pose_index = thread::index_1d().get();
    if pose_index >= num_poses as usize {
        return;
    }
    unsafe {
        let pose = *poses.add(pose_index);
        // Joint moving offsets index the shared array. Its atom values are ligand-local.
        local_opt::run_bfgs_thread(
            0,
            grid,
            header,
            atoms.add(pose.atom_offset as usize),
            joints.add(pose.joint_offset as usize),
            moving_atoms,
            pairs.add(pose.pair_offset as usize),
            weights,
            configs.add(pose.config_index as usize),
            in_trans.add(pose_index),
            in_quat.add(pose_index),
            in_torsions.add(pose.torsion_offset as usize),
            out_trans.add(pose_index),
            out_quat.add(pose_index),
            out_torsions.add(pose.torsion_offset as usize),
            out_summary.add(pose_index),
            work_coords.add(pose.coord_offset as usize),
            work_atom_grads.add(pose.coord_offset as usize),
            work_vecs.add(pose.vec_offset as usize),
            work_hessian.add(pose.aux_offset as usize),
            pose.num_atoms,
            pose.num_torsions,
            pose.num_pairs,
        );
    }
}

/// OPT-01: L-BFGS (`m <= 7`) with Armijo backtracking, one pose per thread.
///
/// # Safety
/// Parameter buffers and workspace strides must satisfy `kernels/fd_cuda_abi.h`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_local_opt_lbfgs_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdLocalOptConfigF32,
    in_trans: *const FdVec3F32,
    in_quat: *const FdVec4F32,
    in_torsions: *const f32,
    out_trans: *mut FdVec3F32,
    out_quat: *mut FdVec4F32,
    out_torsions: *mut f32,
    out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    num_poses: u32,
) {
    let pose = thread::index_1d().get();
    if pose >= num_poses as usize {
        return;
    }
    unsafe {
        local_opt::run_lbfgs_thread::<false>(
            pose,
            grid,
            header,
            atoms,
            joints,
            moving_atoms,
            pairs,
            weights,
            config,
            in_trans,
            in_quat,
            in_torsions,
            out_trans,
            out_quat,
            out_torsions,
            out_summary,
            work_coords,
            work_atom_grads,
            work_vecs,
            work_hessian,
            num_atoms,
            num_torsions,
            num_pairs,
        );
    }
}

/// OPT-02: Cautious L-BFGS with weak-Wolfe bracketing, one pose per thread.
///
/// # Safety
/// Parameter buffers and workspace strides must satisfy `kernels/fd_cuda_abi.h`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_local_opt_cautious_lbfgs_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdLocalOptConfigF32,
    in_trans: *const FdVec3F32,
    in_quat: *const FdVec4F32,
    in_torsions: *const f32,
    out_trans: *mut FdVec3F32,
    out_quat: *mut FdVec4F32,
    out_torsions: *mut f32,
    out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    num_poses: u32,
) {
    let pose = thread::index_1d().get();
    if pose >= num_poses as usize {
        return;
    }
    unsafe {
        local_opt::run_lbfgs_thread::<true>(
            pose,
            grid,
            header,
            atoms,
            joints,
            moving_atoms,
            pairs,
            weights,
            config,
            in_trans,
            in_quat,
            in_torsions,
            out_trans,
            out_quat,
            out_torsions,
            out_summary,
            work_coords,
            work_atom_grads,
            work_vecs,
            work_hessian,
            num_atoms,
            num_torsions,
            num_pairs,
        );
    }
}

/// OPT-03: ADADELTA with step-norm cap, one pose per thread.
///
/// # Safety
/// Parameter buffers and workspace strides must satisfy `kernels/fd_cuda_abi.h`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_local_opt_adadelta_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdLocalOptConfigF32,
    in_trans: *const FdVec3F32,
    in_quat: *const FdVec4F32,
    in_torsions: *const f32,
    out_trans: *mut FdVec3F32,
    out_quat: *mut FdVec4F32,
    out_torsions: *mut f32,
    out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    num_poses: u32,
) {
    let pose = thread::index_1d().get();
    if pose >= num_poses as usize {
        return;
    }
    unsafe {
        local_opt::run_adadelta_thread(
            pose,
            grid,
            header,
            atoms,
            joints,
            moving_atoms,
            pairs,
            weights,
            config,
            in_trans,
            in_quat,
            in_torsions,
            out_trans,
            out_quat,
            out_torsions,
            out_summary,
            work_coords,
            work_atom_grads,
            work_vecs,
            work_hessian,
            num_atoms,
            num_torsions,
            num_pairs,
        );
    }
}

macro_rules! cooperative_local_opt_entry {
    ($name:ident, $solver:ident, $block:literal $(, param = $incident:ident)? $(, arg = $arg:expr)?) => {
        /// Run the selected local optimizer using four warps per CTA.
        /// # Safety
        /// Launch 128 threads per CTA with checked pose-major arrays and solver workspace.
        /// The block BFGS/LBFGS entries also take `block_incident`, shared by all
        /// poses: `num_atoms + 1` offsets into the entry region that follows them,
        /// then `2 * num_pairs` words `(pair_index << 1) | side` (0 = atom A,
        /// 1 = atom B), sorted by pair index within each atom.
        #[kernel]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            grid: *const f32,
            header: *const FdGridHeaderF32,
            atoms: *const FdLocalOptAtomF32,
            joints: *const FdTorsionJointU32,
            moving_atoms: *const u32,
            pairs: *const FdIntraPairU32,
            weights: *const FdVinaWeightsF32,
            config: *const FdLocalOptConfigF32,
            in_trans: *const FdVec3F32,
            in_quat: *const FdVec4F32,
            in_torsions: *const f32,
            out_trans: *mut FdVec3F32,
            out_quat: *mut FdVec4F32,
            out_torsions: *mut f32,
            out_summary: *mut FdLocalOptSummaryF32,
            work_coords: *mut FdVec3F32,
            work_atom_grads: *mut FdVec3F32,
            work_vecs: *mut f32,
            work_hessian: *mut f32,
            num_atoms: u32,
            num_torsions: u32,
            num_pairs: u32,
            num_poses: u32,
            $($incident: *const u32,)?
        ) {
            let lane = if $block {
                thread::threadIdx_x()
            } else {
                warp::lane_id()
            };
            let pose = if $block {
                thread::blockIdx_x() as usize
            } else {
                (thread::blockIdx_x() as usize) * 4 + warp::warp_id() as usize
            };
            if pose >= num_poses as usize {
                return;
            }
            unsafe {
                local_opt::$solver::<$block>(
                    pose,
                    lane,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    config,
                    in_trans,
                    in_quat,
                    in_torsions,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                    work_coords,
                    work_atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    $($arg,)?
                );
            }
        }
    };
}
cooperative_local_opt_entry!(
    fd_vina_local_opt_bfgs_warp_f32,
    run_bfgs_group,
    false,
    arg = ()
);
cooperative_local_opt_entry!(
    fd_vina_local_opt_lbfgs_warp_f32,
    run_lbfgs_group,
    false,
    arg = ()
);
cooperative_local_opt_entry!(fd_vina_first_order_warp_f32, run_first_order, false);
cooperative_local_opt_entry!(
    fd_vina_local_opt_bfgs_block_f32,
    run_bfgs_group,
    true,
    param = block_incident,
    arg = block_incident
);
cooperative_local_opt_entry!(
    fd_vina_local_opt_lbfgs_block_f32,
    run_lbfgs_group,
    true,
    param = block_incident,
    arg = block_incident
);

macro_rules! mc_chunk_kernel {
    (@objective $chain:ident) => { () };
    (@objective $chain:ident, $repulsion:ident, $log:ident, $angles:ident) => {
        local_opt::StericSlot::new($chain, $repulsion, $log, $angles)
    };
    // Entries without the trailing deferred-staging pointers never stage.
    (@stage) => { () };
    (@stage $stage:ident, $plan:ident) => {
        local_opt::DeferredStage {
            pair_stage: $stage,
            torsion_plan: $plan,
        }
    };
    (
        $(#[$attr:meta])*
        $name:ident,
        warps_per_block = $warps_per_block:expr,
        shared_storage = $shared_storage:literal,
        sync_after_state_load = $sync_after_state_load:literal
        $(, steric = ($repulsion:ident, $log:ident, $angles:ident))?
        $(, deferred_pair_stage = $stage:ident, torsion_plan = $plan:ident)?
    ) => {
        #[kernel]
        $(#[$attr])*
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            grid: *const f32,
            header: *const FdGridHeaderF32,
            atoms: *const FdLocalOptAtomF32,
            joints: *const FdTorsionJointU32,
            moving_atoms: *const u32,
            pairs: *const FdIntraPairU32,
            weights: *const FdVinaWeightsF32,
            mc_config: *const FdMcConfigF32,
            chain_states: *mut FdMcChainStateF32,
            cur_trans: *mut FdVec3F32,
            cur_quat: *mut FdVec4F32,
            cur_torsions: *mut f32,
            best_trans: *mut FdVec3F32,
            best_quat: *mut FdVec4F32,
            best_torsions: *mut f32,
            trial_in_trans: *mut FdVec3F32,
            trial_in_quat: *mut FdVec4F32,
            trial_in_torsions: *mut f32,
            trial_out_trans: *mut FdVec3F32,
            trial_out_quat: *mut FdVec4F32,
            trial_out_torsions: *mut f32,
            trial_out_summary: *mut FdLocalOptSummaryF32,
            work_coords: *mut FdVec3F32,
            work_atom_grads: *mut FdVec3F32,
            work_vecs: *mut f32,
            work_hessian: *mut f32,
            num_atoms: u32,
            num_torsions: u32,
            num_pairs: u32,
            num_chains: u32,
            $($repulsion: *const f32, $log: *mut abi::FdStericSolveF32, $angles: *mut f32,)?
            $($stage: *mut f32, $plan: *const u32,)?
        ) {
            let lane = warp::lane_id();
            let warp_in_block = warp::warp_id() as usize;
            let warps_per_block: usize = $warps_per_block;
            let chain = (thread::blockIdx_x() as usize) * warps_per_block + warp_in_block;
            let na = num_atoms as usize;
            let shared_atoms = if $shared_storage && num_atoms > 0 && num_atoms <= 64 {
                let base = DynamicSharedArray::<FdLocalOptAtomF32, 16>::get();
                let mut atom = thread::threadIdx_x() as usize;
                while atom < na {
                    unsafe { *base.add(atom) = *atoms.add(atom) };
                    atom += warps_per_block * 32;
                }
                // Tail warps must participate in the descriptor copy and publication.
                thread::sync_threads();
                Some(base)
            } else {
                None
            };
            // Each tail-chain exit is uniform across all 32 lanes.
            if chain >= num_chains as usize {
                return;
            }
            unsafe {
                let (atoms, coords, atom_grads) = if let Some(base) = shared_atoms {
                    let all_coords = base.add(na).cast::<FdVec3F32>();
                    let all_grads = all_coords.add(warps_per_block * na);
                    let warp_offset = warp_in_block * na;
                    (
                        base.cast_const(),
                        all_coords.add(warp_offset),
                        all_grads.add(warp_offset),
                    )
                } else {
                    let chain_offset = chain * na;
                    (
                        atoms,
                        work_coords.add(chain_offset),
                        work_atom_grads.add(chain_offset),
                    )
                };
                local_opt::run_mc_chunk::<$sync_after_state_load, _>(
                    mc_chunk_kernel!(@objective chain $(, $repulsion, $log, $angles)?),
                    chain,
                    lane,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    mc_config,
                    chain_states,
                    cur_trans,
                    cur_quat,
                    cur_torsions,
                    best_trans,
                    best_quat,
                    best_torsions,
                    trial_in_trans,
                    trial_in_quat,
                    trial_in_torsions,
                    trial_out_trans,
                    trial_out_quat,
                    trial_out_torsions,
                    trial_out_summary,
                    coords,
                    atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    mc_chunk_kernel!(@stage $($stage, $plan)?),
                );
            }
        }
    };
}

mc_chunk_kernel!(
    /// Bounded GPU-resident Metropolis Monte Carlo search, with four chains per
    /// block. Each warp runs optional initial minimization and up to
    /// `mc_config.chunk_steps` proposals for its chain.
    ///
    /// # Safety
    /// Require `num_chains > 0` and launch a 1D grid with
    /// `num_chains.div_ceil(4)` blocks of `(128, 1, 1)` threads and zero dynamic
    /// shared memory. All buffers must satisfy `fd-cuda` MC workspace stride and
    /// length invariants.
    fd_vina_mc_chunk_f32,
    warps_per_block = 4,
    shared_storage = false,
    sync_after_state_load = true
);

mc_chunk_kernel!(
    /// One exploration interval for the 16 fixed steric-cooperative-v1 slots.
    /// Currents and best states use each slot's own Hamiltonian, never a common ranking.
    ///
    /// # Safety
    /// Same launch and buffers as `fd_vina_mc_chunk_f32`, with exactly 16
    /// chains, Vina BFGS, and a read-only weighted intermolecular repulsion
    /// grid matching the full hard grid's layout, geometry and lifetime.
    /// The two optional log pointers are both null or address
    /// `16 * (max_init_attempts + chunk_steps)` distinct entries and the
    /// same number of torsion vectors. The host checks all product bounds.
    fd_vina_steric_mc_chunk_f32,
    warps_per_block = 4,
    shared_storage = false,
    sync_after_state_load = true,
    steric = (repulsion, observations, observation_torsions)
);

mc_chunk_kernel!(
    /// Bounded GPU-resident Metropolis Monte Carlo search with one chain per
    /// warp. Uses the parameter ABI of `fd_vina_mc_chunk_f32`.
    ///
    /// # Safety
    /// Require `num_chains > 0`, `num_atoms > 0`, and a 1D grid of
    /// `num_chains.div_ceil(block_x / 32)` blocks. Launch with
    /// `(block_x, 1, 1)` threads, where `block_x` is 32, 64, 128, or 256.
    /// For up to 64 atoms, provide exactly `num_atoms * (32 + 32 * (block_x / 32))`
    /// dynamic shared bytes: one 32-byte descriptor per atom, followed by all
    /// warps' 16-byte coordinates and then all warps' 16-byte gradients.
    /// For larger ligands, provide zero dynamic shared bytes and use the usual
    /// global coordinate and gradient buffers. Global storage used by either
    /// path must satisfy the `fd-cuda` MC workspace stride and length invariants.
    ///
    /// The trailing `pair_stage` pointer is the experimental deferred ordered
    /// pair-gradient workspace. It must be null, or address at least
    /// `num_chains * 3 * num_pairs` writable floats that alias no other launch
    /// buffer and stay leased through completion. It is read and written only
    /// while the private ordered OPT-00 MC policy bit is set, where every chain
    /// owns the disjoint `3 * num_pairs` span at `chain * 3 * num_pairs`.
    ///
    /// The final `torsion_plan` pointer must be non-null exactly when
    /// evaluations are staged (`pair_stage` non-null and the ordered policy bit
    /// set). It is a read-only schedule shared by all chains, of
    /// `1 + num_torsions + 2 * total_moving` words: the round count, one
    /// cumulative exclusive item end per round (unused words zero), then
    /// `(joint, atom)` items. It must list every `(joint, moving atom)` entry
    /// once, in stable dependency rounds: each round holds complete, mutually
    /// independent joints totalling at most 32 items, or one joint with more.
    #[cuda_device::launch_contract(
        domain = 1,
        dynamic_shared_range = (0, 18432),
        dynamic_shared_alignment = 16
    )]
    #[cuda_device::launch_bounds(256, 2)]
    fd_vina_mc_chunk_warp_f32,
    warps_per_block = (thread::blockDim_x() / 32) as usize,
    shared_storage = true,
    sync_after_state_load = false,
    deferred_pair_stage = pair_stage,
    torsion_plan = torsion_plan
);

/// Dedicated OPT00 ordered BFGS warp MC entry with the exact parameter ABI of
/// `fd_vina_mc_chunk_warp_f32`.
///
/// Omits L-BFGS, steric, atomic, and unstaged ordered paths to shrink stack
/// frame and register spills while keeping identical ordered FP32 arithmetic
/// and reduction order.
///
/// # Safety
/// Same launch and buffer preconditions as `fd_vina_mc_chunk_warp_f32`, and
/// additionally requires non-null `pair_stage` and `torsion_plan`,
/// `mc_config.optimizer_variant == FD_MC_OPT_BFGS`, and
/// `mc_config.opt.lbfgs_history & (1 << 30) != 0`.
#[kernel]
#[cuda_device::launch_contract(
    domain = 1,
    dynamic_shared_range = (0, 18432),
    dynamic_shared_alignment = 16
)]
#[cuda_device::launch_bounds(256, 2)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_mc_chunk_warp_opt00_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    mc_config: *const FdMcConfigF32,
    chain_states: *mut FdMcChainStateF32,
    cur_trans: *mut FdVec3F32,
    cur_quat: *mut FdVec4F32,
    cur_torsions: *mut f32,
    best_trans: *mut FdVec3F32,
    best_quat: *mut FdVec4F32,
    best_torsions: *mut f32,
    trial_in_trans: *mut FdVec3F32,
    trial_in_quat: *mut FdVec4F32,
    trial_in_torsions: *mut f32,
    trial_out_trans: *mut FdVec3F32,
    trial_out_quat: *mut FdVec4F32,
    trial_out_torsions: *mut f32,
    trial_out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    num_chains: u32,
    pair_stage: *mut f32,
    torsion_plan: *const u32,
) {
    let lane = warp::lane_id();
    let warp_in_block = warp::warp_id() as usize;
    let warps_per_block: usize = (thread::blockDim_x() / 32) as usize;
    let chain = (thread::blockIdx_x() as usize) * warps_per_block + warp_in_block;
    let na = num_atoms as usize;
    let shared_atoms = if num_atoms > 0 && num_atoms <= 64 {
        let base = DynamicSharedArray::<FdLocalOptAtomF32, 16>::get();
        let mut atom = thread::threadIdx_x() as usize;
        while atom < na {
            unsafe { *base.add(atom) = *atoms.add(atom) };
            atom += warps_per_block * 32;
        }
        // Tail warps must participate in the descriptor copy and publication.
        thread::sync_threads();
        Some(base)
    } else {
        None
    };
    if chain >= num_chains as usize {
        return;
    }
    unsafe {
        let (atoms, coords, atom_grads) = if let Some(base) = shared_atoms {
            let all_coords = base.add(na).cast::<FdVec3F32>();
            let all_grads = all_coords.add(warps_per_block * na);
            let warp_offset = warp_in_block * na;
            (
                base.cast_const(),
                all_coords.add(warp_offset),
                all_grads.add(warp_offset),
            )
        } else {
            let chain_offset = chain * na;
            (
                atoms,
                work_coords.add(chain_offset),
                work_atom_grads.add(chain_offset),
            )
        };
        local_opt::run_mc_chunk_opt00_warp(
            chain,
            lane,
            grid,
            header,
            atoms,
            joints,
            moving_atoms,
            pairs,
            weights,
            mc_config,
            chain_states,
            cur_trans,
            cur_quat,
            cur_torsions,
            best_trans,
            best_quat,
            best_torsions,
            trial_in_trans,
            trial_in_quat,
            trial_in_torsions,
            trial_out_trans,
            trial_out_quat,
            trial_out_torsions,
            trial_out_summary,
            coords,
            atom_grads,
            work_vecs,
            work_hessian,
            num_atoms,
            num_torsions,
            num_pairs,
            pair_stage,
            torsion_plan,
        );
    }
}

/// One warp per chain, with checked disjoint topology, pose and scratch
/// spans from the shared-grid ragged packing. Completed task slots may be
/// masked at a chunk boundary using a zero max_init_attempts in their config.
///
/// # Safety
/// Launch with 128 threads per block. All descriptors, mutable spans and
/// per-task BFGS or L-BFGS configurations must be validated by the host.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_mc_chunk_ragged_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving_atoms: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    mc_config: *const FdMcConfigF32,
    chain_states: *mut FdMcChainStateF32,
    cur_trans: *mut FdVec3F32,
    cur_quat: *mut FdVec4F32,
    cur_torsions: *mut f32,
    best_trans: *mut FdVec3F32,
    best_quat: *mut FdVec4F32,
    best_torsions: *mut f32,
    trial_in_trans: *mut FdVec3F32,
    trial_in_quat: *mut FdVec4F32,
    trial_in_torsions: *mut f32,
    trial_out_trans: *mut FdVec3F32,
    trial_out_quat: *mut FdVec4F32,
    trial_out_torsions: *mut f32,
    trial_out_summary: *mut FdLocalOptSummaryF32,
    work_coords: *mut FdVec3F32,
    work_atom_grads: *mut FdVec3F32,
    work_vecs: *mut f32,
    work_hessian: *mut f32,
    descriptors: *const FdRaggedLocalOptPoseU32,
    num_chains: u32,
) {
    let chain = thread::blockIdx_x() as usize * 4 + warp::warp_id() as usize;
    if chain >= num_chains as usize {
        return;
    }
    unsafe {
        let pose = *descriptors.add(chain);
        let cfg = mc_config.add(pose.config_index as usize);
        if (*cfg).max_init_attempts == 0 {
            return;
        }
        let tor = pose.torsion_offset as usize;
        let coord = pose.coord_offset as usize;
        local_opt::run_mc_chunk::<true, _>(
            (),
            0,
            warp::lane_id(),
            grid,
            header,
            atoms.add(pose.atom_offset as usize),
            joints.add(pose.joint_offset as usize),
            moving_atoms,
            pairs.add(pose.pair_offset as usize),
            weights,
            cfg,
            chain_states.add(chain),
            cur_trans.add(chain),
            cur_quat.add(chain),
            cur_torsions.add(tor),
            best_trans.add(chain),
            best_quat.add(chain),
            best_torsions.add(tor),
            trial_in_trans.add(chain),
            trial_in_quat.add(chain),
            trial_in_torsions.add(tor),
            trial_out_trans.add(chain),
            trial_out_quat.add(chain),
            trial_out_torsions.add(tor),
            trial_out_summary.add(chain),
            work_coords.add(coord),
            work_atom_grads.add(coord),
            work_vecs.add(pose.vec_offset as usize),
            work_hessian.add(pose.aux_offset as usize),
            pose.num_atoms,
            pose.num_torsions,
            pose.num_pairs,
            // Ragged packing keeps the atomic or in-loop ordered accumulation.
            (),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_neg_f64_matches_std() {
        for i in 0..=400 {
            let x = -(i as f64) * 0.25;
            let got = exp_neg_f64(x);
            let want = x.exp();
            let rel = (got - want).abs() / want.max(1e-300);
            assert!(rel < 1e-13, "x={x}: got={got}, want={want}, rel={rel}");
        }
        assert_eq!(exp_neg_f64(0.0), 1.0);
        assert_eq!(exp_neg_f64(-750.0), 0.0);
    }
}

mod local_opt {
    include!("steric_exchange.rs");
    include!("first_order.rs");
    use super::abi::{
        FD_ACCEPTOR, FD_DONOR, FD_HYDROPHOBIC, FD_LBFGS_MAX_HISTORY, FD_MC_OPT_BFGS,
        FD_MC_OPT_LBFGS, FD_NO_XS_TYPE, FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED,
        FD_OPT_LINE_SEARCH_FAILED, FD_OPT_MAX_EVALUATIONS, FD_OPT_MAX_ITERATIONS,
        FD_OPT_NUMERICAL_FAILURE, FD_PAIR_NONFINITE, FD_PAIR_OK, FD_PAIR_SINGULAR,
        FD_PROFILE_VINARDO, FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32,
        FdLocalOptConfigF32, FdLocalOptSummaryF32, FdMcChainStateF32, FdMcConfigF32,
        FdPairEvalOutF32, FdStericSolveF32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
        FdVinaWeightsF32,
    };
    #[cfg(test)]
    use super::scoring_float as float;
    use super::{
        atomic_add_vec3, clamp_f32, exp_f32_ptx, sample_axis, scoring_float,
        vinardo_energy_derivative,
    };
    #[cfg(not(test))]
    use cuda_device::float;
    use cuda_device::warp;

    #[inline(always)]
    fn abs_f32(x: f32) -> f32 {
        if x < 0.0 { -x } else { x }
    }

    #[inline(always)]
    fn max_f32(a: f32, b: f32) -> f32 {
        if a > b { a } else { b }
    }

    #[inline(always)]
    fn min_f32(a: f32, b: f32) -> f32 {
        if a < b { a } else { b }
    }

    #[inline(never)]
    fn sincos_f32_cold(x: f32) -> (f32, f32) {
        if !x.is_finite() {
            return (f32::NAN, f32::NAN);
        }
        const FRAC_2_PI: f64 = 0.6366197723675814_f64;
        let pi_2_hi = f64::from_bits(0x3ff9_21fb_5440_0000);
        let pi_2_lo = f64::from_bits(0x3dd0_b461_1a62_6331);
        let xf = f64::from(x);
        let qf = xf * FRAC_2_PI;
        let q = if qf >= 0.0 {
            (qf + 0.5) as i64
        } else {
            (qf - 0.5) as i64
        };
        let qd = q as f64;
        let r = (xf - qd * pi_2_hi) - qd * pi_2_lo;
        let r2 = r * r;

        let sin_r = r
            * (1.0_f64
                + r2 * ((-1.0_f64 / 6.0_f64)
                    + r2 * ((1.0_f64 / 120.0_f64)
                        + r2 * ((-1.0_f64 / 5_040.0_f64)
                            + r2 * ((1.0_f64 / 362_880.0_f64)
                                + r2 * ((-1.0_f64 / 39_916_800.0_f64)
                                    + r2 * (1.0_f64 / 6_227_020_800.0_f64)))))));
        let cos_r = 1.0_f64
            + r2 * (-0.5_f64
                + r2 * ((1.0_f64 / 24.0_f64)
                    + r2 * ((-1.0_f64 / 720.0_f64)
                        + r2 * ((1.0_f64 / 40_320.0_f64)
                            + r2 * ((-1.0_f64 / 3_628_800.0_f64)
                                + r2 * ((1.0_f64 / 479_001_600.0_f64)
                                    - r2 * (1.0_f64 / 87_178_291_200.0_f64)))))));
        let (so, co) = match q.rem_euclid(4) {
            0 => (sin_r, cos_r),
            1 => (cos_r, -sin_r),
            2 => (-sin_r, -cos_r),
            _ => (-cos_r, sin_r),
        };
        (so as f32, co as f32)
    }

    /// Pure-FP32 Cody-Waite FMA range-reduced `sincos(x)` for the `|x| <= 105_615` hot path (falls back to `f64` outside).
    #[inline(always)]
    fn sincos_f32(x: f32) -> (f32, f32) {
        if !(abs_f32(x) <= 105_615.0_f32) {
            return sincos_f32_cold(x);
        }
        const FRAC_2_PI: f32 = f32::from_bits(0x3f22_f983);
        const ROUND_BIAS: f32 = 12_582_912.0_f32; // 1.5 * 2^23
        const NEG_PIO2_1: f32 = f32::from_bits(0xbfc9_0fda);
        const NEG_PIO2_2: f32 = f32::from_bits(0xb3a2_2168);
        const NEG_PIO2_3: f32 = f32::from_bits(0xa7c2_34c5);

        let qf = ((x * FRAC_2_PI) + ROUND_BIAS) - ROUND_BIAS;
        let q = qf as i32;
        let mut r = float::fma_rn_f32(qf, NEG_PIO2_1, x);
        r = float::fma_rn_f32(qf, NEG_PIO2_2, r);
        r = float::fma_rn_f32(qf, NEG_PIO2_3, r);
        let r2 = r * r;

        let sp = float::fma_rn_f32(r2, f32::from_bits(0xb94d_4153), f32::from_bits(0x3c08_85e4));
        let sp = float::fma_rn_f32(r2, sp, f32::from_bits(0xbe2a_aaa8));
        let sin_r = float::fma_rn_f32(r * r2, sp, r);

        let cp = float::fma_rn_f32(r2, f32::from_bits(0x37cb_ac00), f32::from_bits(0xbab6_07ed));
        let cp = float::fma_rn_f32(r2, cp, f32::from_bits(0x3d2a_aabb));
        let cp = float::fma_rn_f32(r2, cp, f32::from_bits(0xbeff_ffff));
        let cos_r = float::fma_rn_f32(r2, cp, 1.0_f32);

        match q & 3 {
            0 => (sin_r, cos_r),
            1 => (cos_r, -sin_r),
            2 => (-sin_r, -cos_r),
            _ => (-cos_r, sin_r),
        }
    }

    #[inline(never)]
    fn wrap_angle_pi_f32_cold(angle: f32) -> f32 {
        if !angle.is_finite() {
            return f32::NAN;
        }
        const PI: f32 = core::f32::consts::PI;
        const TAU: f32 = core::f32::consts::TAU;
        const TAU_F64: f64 = core::f64::consts::TAU;
        let q = (f64::from(angle) / TAU_F64) as i64 as f64;
        let mut a = (f64::from(angle) - q * TAU_F64) as f32;
        if a <= -PI {
            a += TAU;
        } else if a > PI {
            a -= TAU;
        }
        a + 0.0
    }

    #[inline(always)]
    pub(super) fn wrap_angle_pi_f32(angle: f32) -> f32 {
        const PI: f32 = core::f32::consts::PI;
        const TAU: f32 = core::f32::consts::TAU;
        if angle > -PI && angle <= PI {
            return angle + 0.0;
        }
        if !(abs_f32(angle) <= 12_800.0_f32) {
            return wrap_angle_pi_f32_cold(angle);
        }
        const INV_TAU: f32 = 0.159_154_94_f32;
        const ROUND_BIAS: f32 = 12_582_912.0_f32;
        const TAU_1: f32 = 6.282_226_6_f32; // 0x40c90800
        const TAU_2: f32 = 0.000_958_681_1_f32; // 0x3a7b5000
        const TAU_3: f32 = 6.357_302e-8_f32; // 0x338885a3

        let qf = float::fma_rn_f32(angle, INV_TAU, ROUND_BIAS) - ROUND_BIAS;
        let mut a = float::fma_rn_f32(-qf, TAU_1, angle);
        a = float::fma_rn_f32(-qf, TAU_2, a);
        a = float::fma_rn_f32(-qf, TAU_3, a);
        if a <= -PI {
            a += TAU;
        } else if a > PI {
            a -= TAU;
        }
        a + 0.0
    }

    #[inline(always)]
    const fn local_opt_aux_stride(dim: usize) -> usize {
        let sq = dim * dim;
        let ring = 2 * (FD_LBFGS_MAX_HISTORY as usize) * (dim + 1);
        if sq > ring { sq } else { ring }
    }

    #[inline(always)]
    pub(crate) unsafe fn atom_eval<const GRADIENT: bool>(
        grid: *const f32,
        h: FdGridHeaderF32,
        a: FdLocalOptAtomF32,
        p: FdVec3F32,
    ) -> (f32, f32, f32, FdVec3F32) {
        let (ix, x, sx) = sample_axis::<GRADIENT>(
            p.x,
            h.origin_x,
            h.spacing,
            h.nx,
            h.box_min_x,
            h.box_max_x,
            h.projects_to_box(),
        );
        let (iy, y, sy) = sample_axis::<GRADIENT>(
            p.y,
            h.origin_y,
            h.spacing,
            h.ny,
            h.box_min_y,
            h.box_max_y,
            h.projects_to_box(),
        );
        let (iz, z, sz) = sample_axis::<GRADIENT>(
            p.z,
            h.origin_z,
            h.spacing,
            h.nz,
            h.box_min_z,
            h.box_max_z,
            h.projects_to_box(),
        );

        let mut e = 0.0_f32;
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        let mut gz = 0.0_f32;

        let type_z_base = (a.type_id as usize) * (h.nz as usize);
        let ny = h.ny as usize;
        let nx = h.nx as usize;

        let mut dz = 0u32;
        while dz < 2 {
            let wz = if dz != 0 { z } else { 1.0 - z };
            let d_z = if dz != 0 { 1.0 } else { -1.0 };
            let z_off = (type_z_base + (iz + dz) as usize) * ny;
            let mut dy = 0u32;
            while dy < 2 {
                let wy = if dy != 0 { y } else { 1.0 - y };
                let d_y = if dy != 0 { 1.0 } else { -1.0 };
                let y_off = (z_off + (iy + dy) as usize) * nx + (ix as usize);
                let mut dx = 0u32;
                while dx < 2 {
                    let value = unsafe { *grid.add(y_off + dx as usize) };
                    let wx = if dx != 0 { x } else { 1.0 - x };
                    let d_x = if dx != 0 { 1.0 } else { -1.0 };
                    e += value * wx * wy * wz;
                    if GRADIENT {
                        gx += value * d_x * wy * wz * sx;
                        gy += value * wx * d_y * wz * sy;
                        gz += value * wx * wy * d_z * sz;
                    }
                    dx += 1;
                }
                dy += 1;
            }
            dz += 1;
        }

        let bx = p.x - clamp_f32(p.x, h.box_min_x, h.box_max_x);
        let by = p.y - clamp_f32(p.y, h.box_min_y, h.box_max_y);
        let bz = p.z - clamp_f32(p.z, h.box_min_z, h.box_max_z);
        let max_viol = max_f32(abs_f32(bx), max_f32(abs_f32(by), abs_f32(bz)));

        let k = h.penalty_stiffness;
        if k > 0.0 {
            let px = k * bx;
            let py = k * by;
            let pz = k * bz;
            let penalty = 0.5 * (px * bx + py * by + pz * bz);
            let gradient = if GRADIENT {
                FdVec3F32 {
                    x: gx + px,
                    y: gy + py,
                    z: gz + pz,
                    _pad: 0.0,
                }
            } else {
                FdVec3F32::default()
            };
            (e, penalty, max_viol, gradient)
        } else {
            (
                e,
                0.0,
                max_viol,
                FdVec3F32 {
                    x: gx,
                    y: gy,
                    z: gz,
                    _pad: 0.0,
                },
            )
        }
    }

    #[inline(always)]
    pub(crate) fn pair_eval_profile<const GRADIENT: bool>(
        a: FdLocalOptAtomF32,
        b: FdLocalOptAtomF32,
        pa: FdVec3F32,
        pb: FdVec3F32,
        w: FdVinaWeightsF32,
        profile_id: u32,
    ) -> FdPairEvalOutF32 {
        let mut result = FdPairEvalOutF32 {
            energy: 0.0,
            grad_x: 0.0,
            grad_y: 0.0,
            grad_z: 0.0,
            status: FD_PAIR_OK,
            _pad: 0,
        };
        let x = pa.x - pb.x;
        let y = pa.y - pb.y;
        let z = pa.z - pb.z;
        let r2 = x * x + y * y + z * z;
        if !r2.is_finite() {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        let r = scoring_float::sqrt_rn_f32(r2);
        if !r.is_finite() {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        if r == 0.0 {
            result.status = FD_PAIR_SINGULAR;
            return result;
        }
        if r < w.cutoff {
            let d = r - a.radius - b.radius;
            let d2 = d * d;
            if !d.is_finite() || !d2.is_finite() {
                result.status = FD_PAIR_NONFINITE;
                return result;
            }
            let hydrophobic = (a.flags & b.flags & FD_HYDROPHOBIC) != 0;
            let hbond = ((a.flags & FD_DONOR) != 0 && (b.flags & FD_ACCEPTOR) != 0)
                || ((b.flags & FD_DONOR) != 0 && (a.flags & FD_ACCEPTOR) != 0);

            let (e, deriv) = if profile_id == FD_PROFILE_VINARDO {
                vinardo_energy_derivative::<GRADIENT>(d, d2, hydrophobic, hbond, w)
            } else {
                let q = d - 3.0;
                let q2 = q * q;
                if !q.is_finite() || !q2.is_finite() {
                    result.status = FD_PAIR_NONFINITE;
                    return result;
                }
                let g1 = exp_f32_ptx(-4.0 * d2);
                let g2 = exp_f32_ptx(-0.25 * q2);
                let mut e = w.gauss1 * g1 + w.gauss2 * g2;
                let mut deriv = if GRADIENT {
                    w.gauss1 * (-8.0 * d * g1) + w.gauss2 * (-0.5 * q * g2)
                } else {
                    0.0
                };
                if d < 0.0 {
                    e += w.repulsion * d2;
                    if GRADIENT {
                        deriv += w.repulsion * 2.0 * d;
                    }
                }
                if hydrophobic {
                    if d <= 0.5 {
                        e += w.hydrophobic;
                    } else if d < 1.5 {
                        e += w.hydrophobic * (1.5 - d);
                        if GRADIENT {
                            deriv -= w.hydrophobic;
                        }
                    }
                }
                if hbond {
                    if d <= -0.7 {
                        e += w.hydrogen_bond;
                    } else if d < 0.0 {
                        e += w.hydrogen_bond * (-d / 0.7);
                        if GRADIENT {
                            deriv -= w.hydrogen_bond / 0.7;
                        }
                    }
                }
                (e, deriv)
            };
            result.energy = e;
            if GRADIENT {
                result.grad_x = (x / r) * deriv;
                result.grad_y = (y / r) * deriv;
                result.grad_z = (z / r) * deriv;
            }
        }
        result
    }

    #[inline(always)]
    pub(crate) fn quat_normalize(q: &mut FdVec4F32) -> bool {
        if !q.w.is_finite() || !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() {
            return false;
        }
        let scale = max_f32(
            max_f32(abs_f32(q.w), abs_f32(q.x)),
            max_f32(abs_f32(q.y), abs_f32(q.z)),
        );
        if scale == 0.0 {
            return false;
        }
        let mut w = q.w / scale;
        let mut x = q.x / scale;
        let mut y = q.y / scale;
        let mut z = q.z / scale;
        let n = float::sqrt_rn_f32(w * w + x * x + y * y + z * z);
        if !n.is_finite() || n == 0.0 {
            return false;
        }
        w /= n;
        x /= n;
        y /= n;
        z /= n;
        let sign = if w != 0.0 {
            if w < 0.0 { -1.0 } else { 1.0 }
        } else if x != 0.0 {
            if x < 0.0 { -1.0 } else { 1.0 }
        } else if y != 0.0 {
            if y < 0.0 { -1.0 } else { 1.0 }
        } else if z != 0.0 {
            if z < 0.0 { -1.0 } else { 1.0 }
        } else {
            1.0
        };
        q.w = w * sign + 0.0;
        q.x = x * sign + 0.0;
        q.y = y * sign + 0.0;
        q.z = z * sign + 0.0;
        true
    }

    #[inline(always)]
    pub(super) fn quat_mul(a: FdVec4F32, b: FdVec4F32) -> FdVec4F32 {
        FdVec4F32 {
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        }
    }

    #[inline(always)]
    pub(super) fn quat_exp(px: f32, py: f32, pz: f32) -> Option<FdVec4F32> {
        if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
            return None;
        }
        let r = float::sqrt_rn_f32(px * px + py * py + pz * pz);
        if !r.is_finite() {
            return None;
        }
        let (w, s) = if r < 0.05 {
            let p2 = r * r;
            (
                1.0 - p2 * (1.0 / 8.0) + (p2 * p2) * (1.0 / 384.0),
                0.5 - p2 * (1.0 / 48.0) + (p2 * p2) * (1.0 / 3840.0),
            )
        } else {
            let (sin_h, cos_h) = sincos_f32(0.5 * r);
            (cos_h, sin_h / r)
        };
        let mut out = FdVec4F32 {
            w,
            x: px * s,
            y: py * s,
            z: pz * s,
        };
        if quat_normalize(&mut out) {
            Some(out)
        } else {
            None
        }
    }

    #[inline(always)]
    fn rotate_vec(q: FdVec4F32, vx: f32, vy: f32, vz: f32) -> (f32, f32, f32) {
        let tx = 2.0 * (q.y * vz - q.z * vy);
        let ty = 2.0 * (q.z * vx - q.x * vz);
        let tz = 2.0 * (q.x * vy - q.y * vx);
        (
            vx + q.w * tx + (q.y * tz - q.z * ty),
            vy + q.w * ty + (q.z * tx - q.x * tz),
            vz + q.w * tz + (q.x * ty - q.y * tx),
        )
    }

    #[inline(always)]
    fn j_left_transpose_mul(
        px: f32,
        py: f32,
        pz: f32,
        gx: f32,
        gy: f32,
        gz: f32,
    ) -> (f32, f32, f32) {
        let r = float::sqrt_rn_f32(px * px + py * py + pz * pz);
        let (c1, c2) = if r < 0.05 {
            let r2 = r * r;
            (
                0.5 - r2 * (1.0 / 24.0) + (r2 * r2) * (1.0 / 720.0),
                (1.0 / 6.0) - r2 * (1.0 / 120.0) + (r2 * r2) * (1.0 / 5040.0),
            )
        } else {
            let (sin_r, cos_r) = sincos_f32(r);
            let r2 = r * r;
            ((1.0 - cos_r) / r2, (r - sin_r) / (r2 * r))
        };
        let kx = py * gz - pz * gy;
        let ky = pz * gx - px * gz;
        let kz = px * gy - py * gx;
        let k2x = py * kz - pz * ky;
        let k2y = pz * kx - px * kz;
        let k2z = px * ky - py * kx;
        (
            gx - c1 * kx + c2 * k2x,
            gy - c1 * ky + c2 * k2y,
            gz - c1 * kz + c2 * k2z,
        )
    }

    #[inline(always)]
    unsafe fn vec_norm(v: *const f32, dim: u32) -> f32 {
        let mut max_abs = 0.0_f32;
        let mut i = 0u32;
        while i < dim {
            let a = abs_f32(unsafe { *v.add(i as usize) });
            if !a.is_finite() {
                return a;
            }
            if a > max_abs {
                max_abs = a;
            }
            i += 1;
        }
        if max_abs == 0.0 {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        let mut j = 0u32;
        while j < dim {
            let s = unsafe { *v.add(j as usize) } / max_abs;
            sum += s * s;
            j += 1;
        }
        max_abs * float::sqrt_rn_f32(sum)
    }

    #[inline(always)]
    unsafe fn vec_dot(a: *const f32, b: *const f32, dim: u32) -> f32 {
        let mut sum = 0.0_f32;
        let mut i = 0u32;
        while i < dim {
            sum += unsafe { *a.add(i as usize) * *b.add(i as usize) };
            i += 1;
        }
        sum
    }

    #[inline(always)]
    unsafe fn reset_identity(h: *mut f32, dim: u32) {
        let d = dim as usize;
        let mut i = 0usize;
        while i < d {
            let mut j = 0usize;
            while j < d {
                unsafe { *h.add(i * d + j) = if i == j { 1.0 } else { 0.0 } };
                j += 1;
            }
            i += 1;
        }
    }

    #[derive(Clone, Copy, Default)]
    struct OptEval {
        inter: f32,
        intra: f32,
        box_pen: f32,
        total: f32,
        viol: f32,
    }

    #[derive(Clone, Copy)]
    struct VinaScorer {
        grid: *const f32,
        hdr: FdGridHeaderF32,
        pairs: *const FdIntraPairU32,
        w: FdVinaWeightsF32,
    }

    #[derive(Clone, Copy)]
    struct OptCtx<S = VinaScorer> {
        scorer: S,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        cfg: FdLocalOptConfigF32,
        t0: FdVec3F32,
        q0: FdVec4F32,
        theta0: *const f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        dim: u32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
    }

    /// One joint's rotation, frozen from the coordinates as they were before any
    /// of its moving atoms (which may include the child) is rewritten.
    #[derive(Clone, Copy)]
    struct TorsionRotation {
        origin: FdVec3F32,
        ux: f32,
        uy: f32,
        uz: f32,
        s: f32,
        cc: f32,
        omc: f32,
    }

    /// Read phase of one joint. `None` rejects a non-finite angle or a
    /// degenerate axis; `Some(None)` is a zero angle, which moves nothing and
    /// never looks at the axis.
    #[inline(always)]
    unsafe fn torsion_rotation(
        coords: *const FdVec3F32,
        jt: FdTorsionJointU32,
        angle: f32,
    ) -> Option<Option<TorsionRotation>> {
        if !angle.is_finite() {
            return None;
        }
        if angle == 0.0 {
            return Some(None);
        }
        let p = unsafe { *coords.add(jt.parent_atom as usize) };
        let ch = unsafe { *coords.add(jt.child_atom as usize) };
        let ax = ch.x - p.x;
        let ay = ch.y - p.y;
        let az = ch.z - p.z;
        let len = float::sqrt_rn_f32(ax * ax + ay * ay + az * az);
        if !len.is_finite() || len <= 1e-6 {
            return None;
        }
        let inv = 1.0 / len;
        let (ux, uy, uz) = (ax * inv, ay * inv, az * inv);
        let (s, cc) = sincos_f32(angle);
        let omc = 1.0 - cc;
        Some(Some(TorsionRotation {
            origin: ch,
            ux,
            uy,
            uz,
            s,
            cc,
            omc,
        }))
    }

    /// Write phase: rotate one moving atom about the frozen axis.
    #[inline(always)]
    unsafe fn rotate_torsion_atom(coords: *mut FdVec3F32, atom: usize, r: TorsionRotation) {
        let TorsionRotation {
            origin: ch,
            ux,
            uy,
            uz,
            s,
            cc,
            omc,
        } = r;
        let ca = unsafe { *coords.add(atom) };
        let vx = ca.x - ch.x;
        let vy = ca.y - ch.y;
        let vz = ca.z - ch.z;
        let udotv = ux * vx + uy * vy + uz * vz;
        let cx = uy * vz - uz * vy;
        let cy = uz * vx - ux * vz;
        let cz = ux * vy - uy * vx;
        unsafe {
            *coords.add(atom) = FdVec3F32 {
                x: ch.x + vx * cc + cx * s + ux * (udotv * omc),
                y: ch.y + vy * cc + cy * s + uy * (udotv * omc),
                z: ch.z + vz * cc + cz * s + uz * (udotv * omc),
                _pad: 0.0,
            };
        }
    }

    // A torsion plan is `1 + num_torsions + 2 * total_moving` words: the round
    // count, one cumulative exclusive item end per round (unused words zero),
    // then `(joint, atom)` items. A round holds complete, mutually independent
    // joints totalling at most 32 items, or a single joint with more.

    /// A lane's read phase over the round of items `[begin, end)`. Its first
    /// item names the only joint it serves: later strides exist only when one
    /// joint fills the round. `Some(None)` also covers lanes without an item.
    #[inline(always)]
    unsafe fn torsion_round_read(
        items: *const u32,
        begin: usize,
        end: usize,
        lane: usize,
        joints: *const FdTorsionJointU32,
        angle_at: impl Fn(usize) -> f32,
        coords: *const FdVec3F32,
    ) -> Option<Option<TorsionRotation>> {
        let k = begin + lane;
        if k >= end {
            return Some(None);
        }
        let j = unsafe { *items.add(2 * k) } as usize;
        unsafe { torsion_rotation(coords, *joints.add(j), angle_at(j)) }
    }

    /// A lane's write phase over the same round, with its cached rotation.
    #[inline(always)]
    unsafe fn torsion_round_write(
        items: *const u32,
        begin: usize,
        end: usize,
        lane: usize,
        rotation: TorsionRotation,
        coords: *mut FdVec3F32,
    ) {
        let mut k = begin + lane;
        while k < end {
            let atom = unsafe { *items.add(2 * k + 1) } as usize;
            unsafe { rotate_torsion_atom(coords, atom, rotation) };
            k += 32;
        }
    }

    #[inline(always)]
    unsafe fn build_torsioned_coords(
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        na: usize,
        nt: usize,
        angle_at: impl Fn(usize) -> f32,
        coords: *mut FdVec3F32,
    ) -> Option<()> {
        let mut i = 0usize;
        while i < na {
            let a = unsafe { *atoms.add(i) };
            unsafe {
                *coords.add(i) = FdVec3F32 {
                    x: a.ref_x,
                    y: a.ref_y,
                    z: a.ref_z,
                    _pad: 0.0,
                };
            }
            i += 1;
        }

        // Each joint uses the axis already transformed by its ancestors.
        let mut j = 0usize;
        while j < nt {
            let jt = unsafe { *joints.add(j) };
            if let Some(rotation) = unsafe { torsion_rotation(coords, jt, angle_at(j)) }? {
                let mut m = 0usize;
                while m < jt.moving_len as usize {
                    let a_idx =
                        unsafe { *moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                    unsafe { rotate_torsion_atom(coords, a_idx, rotation) };
                    m += 1;
                }
            }
            j += 1;
        }
        Some(())
    }

    #[inline(always)]
    unsafe fn apply_rigid_transform(
        coords: *mut FdVec3F32,
        na: usize,
        pivot: FdVec3F32,
        translation: FdVec3F32,
        q: FdVec4F32,
    ) -> Option<FdVec3F32> {
        let piv_wx = pivot.x + translation.x;
        let piv_wy = pivot.y + translation.y;
        let piv_wz = pivot.z + translation.z;
        if !piv_wx.is_finite() || !piv_wy.is_finite() || !piv_wz.is_finite() {
            return None;
        }
        let mut i = 0usize;
        while i < na {
            let ci = unsafe { *coords.add(i) };
            let (rx, ry, rz) = rotate_vec(q, ci.x - pivot.x, ci.y - pivot.y, ci.z - pivot.z);
            let wx = rx + piv_wx;
            let wy = ry + piv_wy;
            let wz = rz + piv_wz;
            if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
                return None;
            }
            unsafe {
                *coords.add(i) = FdVec3F32 {
                    x: wx,
                    y: wy,
                    z: wz,
                    _pad: 0.0,
                };
            }
            i += 1;
        }
        Some(FdVec3F32 {
            x: piv_wx,
            y: piv_wy,
            z: piv_wz,
            _pad: 0.0,
        })
    }

    /// Reconstruct receptor-frame coordinates from the optimizer's returned pose.
    /// The torsions are already wrapped and the returned quaternion is already
    /// normalized, so apply both directly. Output may be partial on failure.
    ///
    /// # Safety
    /// `atoms` and `coords` must cover `num_atoms` entries. `joints` and `torsions`
    /// must cover `num_torsions` entries. Joints must be in parent-before-child
    /// order with validated atom indices and `moving_atoms` spans. The writable
    /// coordinate span must be disjoint from all inputs and exclusively owned.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn accepted_pose_coords(
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        num_atoms: u32,
        num_torsions: u32,
        pivot: FdVec3F32,
        translation: FdVec3F32,
        rotation: FdVec4F32,
        torsions: *const f32,
        coords: *mut FdVec3F32,
    ) -> Option<()> {
        let na = num_atoms as usize;
        let nt = num_torsions as usize;
        let angle_at = |j| unsafe { *torsions.add(j) };
        unsafe {
            build_torsioned_coords(atoms, joints, moving_atoms, na, nt, angle_at, coords)?;
            apply_rigid_transform(coords, na, pivot, translation, rotation)?;
        }
        Some(())
    }

    #[inline(always)]
    unsafe fn vina_cartesian(c: &OptCtx) -> Option<OptEval> {
        let na = c.num_atoms as usize;
        let np = c.num_pairs as usize;
        // 4. Grid lookup, box penalty, and intramolecular pairs.
        let mut inter = 0.0_f32;
        let mut intra = 0.0_f32;
        let mut box_pen = 0.0_f32;
        let mut max_viol = 0.0_f32;
        let mut i = 0usize;
        while i < na {
            let a = unsafe { *c.atoms.add(i) };
            if a.type_id == FD_NO_XS_TYPE {
                unsafe { *c.atom_grads.add(i) = FdVec3F32::default() };
            } else {
                let coord = unsafe { *c.coords.add(i) };
                let (e, p, viol, g) =
                    unsafe { atom_eval::<true>(c.scorer.grid, c.scorer.hdr, a, coord) };
                if !e.is_finite()
                    || !p.is_finite()
                    || !viol.is_finite()
                    || !g.x.is_finite()
                    || !g.y.is_finite()
                    || !g.z.is_finite()
                {
                    return None;
                }
                inter += e;
                box_pen += p;
                if viol > max_viol {
                    max_viol = viol;
                }
                unsafe { *c.atom_grads.add(i) = g };
            }
            i += 1;
        }
        let mut k = 0usize;
        while k < np {
            let pair = unsafe { *c.scorer.pairs.add(k) };
            let a_idx = pair.atom_a as usize;
            let b_idx = pair.atom_b as usize;
            let v = unsafe {
                pair_eval_profile::<true>(
                    *c.atoms.add(a_idx),
                    *c.atoms.add(b_idx),
                    *c.coords.add(a_idx),
                    *c.coords.add(b_idx),
                    c.scorer.w,
                    c.cfg.profile_id,
                )
            };
            if v.status != FD_PAIR_OK
                || !v.energy.is_finite()
                || !v.grad_x.is_finite()
                || !v.grad_y.is_finite()
                || !v.grad_z.is_finite()
            {
                return None;
            }
            intra += v.energy;
            unsafe {
                let ga = c.atom_grads.add(a_idx);
                let gb = c.atom_grads.add(b_idx);
                (*ga).x += v.grad_x;
                (*ga).y += v.grad_y;
                (*ga).z += v.grad_z;
                (*gb).x -= v.grad_x;
                (*gb).y -= v.grad_y;
                (*gb).z -= v.grad_z;
            }
            k += 1;
        }
        let total = inter + intra + box_pen;
        if !inter.is_finite() || !intra.is_finite() || !box_pen.is_finite() || !total.is_finite() {
            return None;
        }

        Some(OptEval {
            inter,
            intra,
            box_pen,
            total,
            viol: max_viol,
        })
    }

    #[inline(always)]
    unsafe fn eval_chart_pose(c: &OptCtx, z: *const f32, grad_z: *mut f32) -> Option<OptEval> {
        unsafe { eval_chart(c, z, grad_z, |c| vina_cartesian(c)) }
    }

    #[inline(always)]
    unsafe fn eval_chart<S>(
        c: &OptCtx<S>,
        z: *const f32,
        grad_z: *mut f32,
        score: impl FnOnce(&OptCtx<S>) -> Option<OptEval>,
    ) -> Option<OptEval> {
        let na = c.num_atoms as usize;
        let nt = c.num_torsions as usize;

        // 1–2. Reference coordinates and torsions in parent-before-child order.
        let angle_at = |j| unsafe { *c.theta0.add(j) + *z.add(6 + j) };
        unsafe {
            build_torsioned_coords(
                c.atoms,
                c.joints,
                c.moving_atoms,
                na,
                nt,
                angle_at,
                c.coords,
            )
        }?;

        // 3. Global rigid transformation in fixed local chart.
        let q_delta = unsafe { quat_exp(*z.add(3), *z.add(4), *z.add(5)) }?;
        let mut q = quat_mul(q_delta, c.q0);
        if !quat_normalize(&mut q) {
            return None;
        }
        let tx = c.t0.x + unsafe { *z };
        let ty = c.t0.y + unsafe { *z.add(1) };
        let tz = c.t0.z + unsafe { *z.add(2) };
        let translation = FdVec3F32 {
            x: tx,
            y: ty,
            z: tz,
            _pad: 0.0,
        };
        let pivot = FdVec3F32 {
            x: c.cfg.pivot_x,
            y: c.cfg.pivot_y,
            z: c.cfg.pivot_z,
            _pad: 0.0,
        };
        let FdVec3F32 {
            x: piv_wx,
            y: piv_wy,
            z: piv_wz,
            ..
        } = unsafe { apply_rigid_transform(c.coords, na, pivot, translation, q) }?;

        let value = score(c)?;
        // 5. Project Cartesian gradients into fixed local chart z = (delta_t, phi, eta).
        let (mut gtx, mut gty, mut gtz) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut gwx, mut gwy, mut gwz) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut i = 0usize;
        while i < na {
            let g = unsafe { *c.atom_grads.add(i) };
            if !g.x.is_finite() || !g.y.is_finite() || !g.z.is_finite() {
                return None;
            }
            gtx += g.x;
            gty += g.y;
            gtz += g.z;
            let ci = unsafe { *c.coords.add(i) };
            let rx = ci.x - piv_wx;
            let ry = ci.y - piv_wy;
            let rz = ci.z - piv_wz;
            gwx += ry * g.z - rz * g.y;
            gwy += rz * g.x - rx * g.z;
            gwz += rx * g.y - ry * g.x;
            i += 1;
        }
        let (gpx, gpy, gpz) =
            unsafe { j_left_transpose_mul(*z.add(3), *z.add(4), *z.add(5), gwx, gwy, gwz) };
        unsafe {
            *grad_z = gtx;
            *grad_z.add(1) = gty;
            *grad_z.add(2) = gtz;
            *grad_z.add(3) = gpx;
            *grad_z.add(4) = gpy;
            *grad_z.add(5) = gpz;
        }

        let mut j = 0usize;
        while j < nt {
            let jt = unsafe { *c.joints.add(j) };
            let p = unsafe { *c.coords.add(jt.parent_atom as usize) };
            let ch = unsafe { *c.coords.add(jt.child_atom as usize) };
            let ax = ch.x - p.x;
            let ay = ch.y - p.y;
            let az = ch.z - p.z;
            let len = float::sqrt_rn_f32(ax * ax + ay * ay + az * az);
            if !len.is_finite() || len <= 1e-6 {
                return None;
            }
            let inv = 1.0 / len;
            let (ux, uy, uz) = (ax * inv, ay * inv, az * inv);
            let (mut tqx, mut tqy, mut tqz) = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut m = 0usize;
            while m < jt.moving_len as usize {
                let a_idx = unsafe { *c.moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                let ca = unsafe { *c.coords.add(a_idx) };
                let rx = ca.x - ch.x;
                let ry = ca.y - ch.y;
                let rz = ca.z - ch.z;
                let g = unsafe { *c.atom_grads.add(a_idx) };
                tqx += ry * g.z - rz * g.y;
                tqy += rz * g.x - rx * g.z;
                tqz += rx * g.y - ry * g.x;
                m += 1;
            }
            unsafe { *grad_z.add(6 + j) = ux * tqx + uy * tqy + uz * tqz };
            j += 1;
        }

        let mut k = 0usize;
        while k < c.dim as usize {
            if !unsafe { *grad_z.add(k) }.is_finite() {
                return None;
            }
            k += 1;
        }

        Some(value)
    }

    #[inline(always)]
    unsafe fn make_trial<S>(
        c: &OptCtx<S>,
        z: *const f32,
        direction: *const f32,
        step: f32,
        z_trial: *mut f32,
    ) -> (bool, bool) {
        let mut finite = true;
        let mut any_changed = false;
        let mut k = 0usize;
        while k < c.dim as usize {
            let zk = unsafe { *z.add(k) };
            let cand = zk + step * unsafe { *direction.add(k) };
            unsafe { *z_trial.add(k) = cand };
            if !cand.is_finite() {
                finite = false;
            }
            if cand != zk {
                any_changed = true;
            }
            k += 1;
        }
        if !finite {
            return (false, any_changed);
        }
        let (p3, p4, p5) = unsafe { (*z_trial.add(3), *z_trial.add(4), *z_trial.add(5)) };
        let phi_norm = float::sqrt_rn_f32(p3 * p3 + p4 * p4 + p5 * p5);
        let ok = phi_norm.is_finite() && phi_norm < c.cfg.max_chart_rotation_rad;
        (ok, any_changed)
    }

    #[inline(always)]
    unsafe fn write_failure<S>(
        c: &OptCtx<S>,
        pose: usize,
        q_out: FdVec4F32,
        wrap: bool,
        evaluations: u32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
    ) {
        unsafe {
            *out_trans.add(pose) = c.t0;
            *out_quat.add(pose) = q_out;
            let mut j = 0usize;
            while j < c.num_torsions as usize {
                let t = *c.theta0.add(j);
                *out_torsions.add(pose * (c.num_torsions as usize) + j) =
                    if wrap { wrap_angle_pi_f32(t) } else { t };
                j += 1;
            }
            *out_summary.add(pose) = FdLocalOptSummaryF32 {
                inter_energy: 0.0,
                intra_energy: 0.0,
                box_penalty: 0.0,
                total_energy: 0.0,
                gradient_norm: 0.0,
                max_box_violation: 0.0,
                iterations: 0,
                evaluations,
                line_search_steps: 0,
                status: FD_OPT_NUMERICAL_FAILURE,
            };
        }
    }

    #[inline(always)]
    unsafe fn write_result<S>(
        c: &OptCtx<S>,
        pose: usize,
        z: *const f32,
        e: OptEval,
        grad_norm: f32,
        iterations: u32,
        evaluations: u32,
        line_search_steps: u32,
        status: u32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
    ) {
        let mut q_out = c.q0;
        if let Some(q_delta) = unsafe { quat_exp(*z.add(3), *z.add(4), *z.add(5)) } {
            let mut q_prod = quat_mul(q_delta, c.q0);
            if quat_normalize(&mut q_prod) {
                q_out = q_prod;
            }
        }
        unsafe {
            *out_trans.add(pose) = FdVec3F32 {
                x: c.t0.x + *z,
                y: c.t0.y + *z.add(1),
                z: c.t0.z + *z.add(2),
                _pad: 0.0,
            };
            *out_quat.add(pose) = q_out;
            let mut j = 0usize;
            while j < c.num_torsions as usize {
                *out_torsions.add(pose * (c.num_torsions as usize) + j) =
                    wrap_angle_pi_f32(*c.theta0.add(j) + *z.add(6 + j));
                j += 1;
            }
            *out_summary.add(pose) = FdLocalOptSummaryF32 {
                inter_energy: e.inter,
                intra_energy: e.intra,
                box_penalty: e.box_pen,
                total_energy: e.total,
                gradient_norm: grad_norm,
                max_box_violation: e.viol,
                iterations,
                evaluations,
                line_search_steps,
                status,
            };
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn opt_begin(
        pose: usize,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
    ) -> Option<(OptCtx, *mut f32, *mut f32, OptEval)> {
        let dim = 6u32 + num_torsions;
        let dim_us = dim as usize;
        let mut q0 = unsafe { *in_quat.add(pose) };
        let t0 = unsafe { *in_trans.add(pose) };
        let c = OptCtx {
            scorer: VinaScorer {
                grid,
                hdr: unsafe { *header },
                pairs,
                w: unsafe { *weights },
            },
            atoms,
            joints,
            moving_atoms,
            cfg: unsafe { *config },
            t0,
            q0,
            theta0: unsafe { in_torsions.add(pose * (num_torsions as usize)) },
            num_atoms,
            num_torsions,
            num_pairs,
            dim,
            coords: unsafe { work_coords.add(pose * (num_atoms as usize)) },
            atom_grads: unsafe { work_atom_grads.add(pose * (num_atoms as usize)) },
        };
        let vecs = unsafe { work_vecs.add(pose * 8 * dim_us) };
        let aux = unsafe { work_hessian.add(pose * local_opt_aux_stride(dim_us)) };

        if !t0.x.is_finite() || !t0.y.is_finite() || !t0.z.is_finite() || !quat_normalize(&mut q0) {
            unsafe {
                write_failure(
                    &c,
                    pose,
                    *in_quat.add(pose),
                    false,
                    0,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
            }
            return None;
        }
        let mut c = c;
        c.q0 = q0;

        let z = vecs;
        let grad = unsafe { vecs.add(2 * dim_us) };
        let mut k = 0usize;
        while k < dim_us {
            unsafe { *z.add(k) = 0.0 };
            k += 1;
        }
        let Some(e0) = (unsafe { eval_chart_pose(&c, z, grad) }) else {
            unsafe {
                write_failure(
                    &c,
                    pose,
                    c.q0,
                    true,
                    1,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
            }
            return None;
        };
        Some((c, vecs, aux, e0))
    }

    /// Single prepared AD4 grid and fixed-chart BFGS/Armijo solve.
    /// # Safety
    /// All device spans are checked by the host before this single-thread launch.
    #[cuda_device::kernel]
    pub unsafe fn fd_ad4_grid_opt00_f32(
        maps: *const f32,
        ligand: *const crate::ad4_abi::GridAtom,
        offsets: *const u32,
        neighbors: *const crate::neighbor_abi::Neighbor,
        score_config: *const crate::ad4_abi::PoseGrid,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        config: *const FdLocalOptConfigF32,
        trans: *const FdVec3F32,
        quat: *const FdVec4F32,
        torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        vecs: *mut f32,
        hessian: *mut f32,
        dimensions: *const u32,
        count: u32,
    ) {
        if count != 1
            || cuda_device::thread::blockIdx_x() != 0
            || cuda_device::thread::threadIdx_x() != 0
        {
            return;
        }
        unsafe {
            let scorer = crate::ad4::GridScorer {
                maps,
                ligand,
                offsets,
                neighbors,
                cfg: *score_config,
            };
            run_scalar_opt00_lane(
                scorer,
                atoms,
                joints,
                moving_atoms,
                config,
                trans,
                quat,
                torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                coords,
                atom_grads,
                vecs,
                hessian,
                dimensions,
                |s, coords, g, n| s.evaluate::<true>(coords, g, n),
                FD_OPT_NUMERICAL_FAILURE,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_scalar_opt00_lane<S: Copy>(
        scorer: S,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        config: *const FdLocalOptConfigF32,
        trans: *const FdVec3F32,
        quat: *const FdVec4F32,
        torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        vecs: *mut f32,
        hessian: *mut f32,
        dimensions: *const u32,
        score: impl Fn(&S, *const FdVec3F32, *mut FdVec3F32, usize) -> Option<(f32, f32, f32, f32)>,
        invalid_status: u32,
    ) {
        let (num_atoms, num_torsions) = unsafe { (*dimensions, *dimensions.add(1)) };
        let dim = 6 + num_torsions;
        unsafe {
            let mut c = OptCtx {
                scorer,
                atoms,
                joints,
                moving_atoms,
                cfg: *config,
                t0: *trans,
                q0: *quat,
                theta0: torsions,
                num_atoms,
                num_torsions,
                num_pairs: 0,
                dim,
                coords,
                atom_grads,
            };
            if !quat_normalize(&mut c.q0) {
                write_failure(
                    &c,
                    0,
                    *quat,
                    false,
                    0,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
                (*out_summary).status = invalid_status;
                return;
            }
            let evaluate = |c: &OptCtx<S>, z, g| {
                eval_chart(c, z, g, |c| {
                    let (inter, intra, box_pen, viol) =
                        score(&c.scorer, c.coords, c.atom_grads, c.num_atoms as usize)?;
                    let total = inter + intra + box_pen;
                    if !total.is_finite() {
                        return None;
                    }
                    Some(OptEval {
                        inter,
                        intra,
                        box_pen,
                        total,
                        viol,
                    })
                })
            };
            for i in 0..dim as usize {
                *vecs.add(i) = 0.0;
            }
            let Some(cur) = evaluate(&c, vecs, vecs.add(2 * dim as usize)) else {
                write_failure(
                    &c,
                    0,
                    c.q0,
                    true,
                    1,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
                (*out_summary).status = invalid_status;
                return;
            };
            solve_bfgs(
                c,
                vecs,
                hessian,
                cur,
                0,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                evaluate,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_bfgs_thread(
        pose: usize,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
    ) {
        let Some((c, vecs, hessian, cur)) = (unsafe {
            opt_begin(
                pose,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                config,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                work_coords,
                work_atom_grads,
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
            )
        }) else {
            return;
        };

        unsafe {
            solve_bfgs(
                c,
                vecs,
                hessian,
                cur,
                pose,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                |c, z, g| eval_chart_pose(c, z, g),
            )
        }
    }

    #[inline(always)]
    unsafe fn solve_bfgs<S>(
        c: OptCtx<S>,
        vecs: *mut f32,
        hessian: *mut f32,
        mut cur: OptEval,
        pose: usize,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        evaluate: impl Fn(&OptCtx<S>, *const f32, *mut f32) -> Option<OptEval>,
    ) {
        let cfg = c.cfg;
        let dim = c.dim;
        let dim_us = dim as usize;
        let z = vecs;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad = unsafe { vecs.add(2 * dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let direction = unsafe { vecs.add(4 * dim_us) };
        let s_vec = unsafe { vecs.add(5 * dim_us) };
        let y_vec = unsafe { vecs.add(6 * dim_us) };
        let hy_vec = unsafe { vecs.add(7 * dim_us) };
        unsafe { reset_identity(hessian, dim) };

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut line_search_steps = 0u32;
        let status;
        let mut grad_norm: f32;

        loop {
            grad_norm = unsafe { vec_norm(grad, dim) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= cfg.gradient_tolerance {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= cfg.max_iterations {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= cfg.max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            let mut dir_ok = true;
            let mut i = 0usize;
            while i < dim_us {
                let mut sum = 0.0_f32;
                let row = unsafe { hessian.add(i * dim_us) };
                let mut j = 0usize;
                while j < dim_us {
                    sum += unsafe { *row.add(j) * *grad.add(j) };
                    j += 1;
                }
                let d = -sum;
                unsafe { *direction.add(i) = d };
                if !d.is_finite() {
                    dir_ok = false;
                }
                i += 1;
            }

            let mut dir_deriv = if dir_ok {
                unsafe { vec_dot(grad, direction, dim) }
            } else {
                0.0
            };
            if !dir_ok || !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                unsafe { reset_identity(hessian, dim) };
                let mut i = 0usize;
                while i < dim_us {
                    unsafe { *direction.add(i) = -*grad.add(i) };
                    i += 1;
                }
                dir_deriv = unsafe { vec_dot(grad, direction, dim) };
            }
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }

            let mut step = cfg.initial_step;
            let mut accepted = false;
            let mut trial = OptEval::default();
            let mut ls = 0u32;
            while ls < cfg.max_line_search_steps {
                if step < cfg.min_step || evaluations >= cfg.max_evaluations {
                    break;
                }
                line_search_steps += 1;
                let (chart_ok, any_changed) =
                    unsafe { make_trial(&c, z, direction, step, z_trial) };
                if chart_ok && any_changed {
                    evaluations += 1;
                    if let Some(ev) = evaluate(&c, z_trial, grad_trial) {
                        let armijo_bound = cur.total + cfg.armijo_c1 * step * dir_deriv;
                        if armijo_bound.is_finite() && ev.total <= armijo_bound {
                            trial = ev;
                            accepted = true;
                            break;
                        }
                    }
                }
                step *= cfg.backtrack_factor;
                ls += 1;
            }

            if !accepted {
                status = if evaluations >= cfg.max_evaluations {
                    FD_OPT_MAX_EVALUATIONS
                } else {
                    FD_OPT_LINE_SEARCH_FAILED
                };
                break;
            }

            let mut k = 0usize;
            while k < dim_us {
                unsafe {
                    *s_vec.add(k) = *z_trial.add(k) - *z.add(k);
                    *y_vec.add(k) = *grad_trial.add(k) - *grad.add(k);
                }
                k += 1;
            }
            let ys = unsafe { vec_dot(y_vec, s_vec, dim) };
            let norm_s = unsafe { vec_norm(s_vec, dim) };
            let norm_y = unsafe { vec_norm(y_vec, dim) };
            let curvature_floor = 1e-7_f32 * norm_s * norm_y;
            if !ys.is_finite() || !curvature_floor.is_finite() || ys <= 0.0 || ys <= curvature_floor
            {
                unsafe { reset_identity(hessian, dim) };
            } else {
                let mut i = 0usize;
                while i < dim_us {
                    let mut sum = 0.0_f32;
                    let row = unsafe { hessian.add(i * dim_us) };
                    let mut j = 0usize;
                    while j < dim_us {
                        sum += unsafe { *row.add(j) * *y_vec.add(j) };
                        j += 1;
                    }
                    unsafe { *hy_vec.add(i) = sum };
                    i += 1;
                }
                let yhy = unsafe { vec_dot(y_vec, hy_vec, dim) };
                let coeff = (1.0 + yhy / ys) / ys;
                if !yhy.is_finite() || !coeff.is_finite() {
                    unsafe { reset_identity(hessian, dim) };
                } else {
                    let mut h_finite = true;
                    let mut i = 0usize;
                    while i < dim_us {
                        let row = unsafe { hessian.add(i * dim_us) };
                        let si = unsafe { *s_vec.add(i) };
                        let hyi = unsafe { *hy_vec.add(i) };
                        let mut j = 0usize;
                        while j < dim_us {
                            let sj = unsafe { *s_vec.add(j) };
                            let hyj = unsafe { *hy_vec.add(j) };
                            let updated = unsafe { *row.add(j) } + coeff * si * sj
                                - (hyi * sj + si * hyj) / ys;
                            unsafe { *row.add(j) = updated };
                            if !updated.is_finite() {
                                h_finite = false;
                            }
                            j += 1;
                        }
                        i += 1;
                    }
                    if !h_finite {
                        unsafe { reset_identity(hessian, dim) };
                    }
                }
            }

            let mut k = 0usize;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += 1;
            }
            cur = trial;
            iterations += 1;
        }

        unsafe {
            write_result(
                &c,
                pose,
                z,
                cur,
                grad_norm,
                iterations,
                evaluations,
                line_search_steps,
                status,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
            );
        }
    }

    #[inline(always)]
    unsafe fn lbfgs_direction(
        grad: *const f32,
        dim: u32,
        s_ring: *const f32,
        y_ring: *const f32,
        rho: *const f32,
        alpha: *mut f32,
        head: u32,
        count: u32,
        cap: u32,
        q: *mut f32,
    ) {
        let dim_us = dim as usize;
        let mut k = 0usize;
        while k < dim_us {
            unsafe { *q.add(k) = *grad.add(k) };
            k += 1;
        }
        let mut n = count;
        while n > 0 {
            let slot = ((head + n - 1) % cap) as usize;
            let a = unsafe { *rho.add(slot) * vec_dot(s_ring.add(slot * dim_us), q, dim) };
            unsafe { *alpha.add(slot) = a };
            let y = unsafe { y_ring.add(slot * dim_us) };
            let mut k = 0usize;
            while k < dim_us {
                unsafe { *q.add(k) -= a * *y.add(k) };
                k += 1;
            }
            n -= 1;
        }
        let mut gamma = 1.0_f32;
        if count > 0 {
            let newest = ((head + count - 1) % cap) as usize;
            let s = unsafe { s_ring.add(newest * dim_us) };
            let y = unsafe { y_ring.add(newest * dim_us) };
            let g = unsafe { vec_dot(s, y, dim) / vec_dot(y, y, dim) };
            if g.is_finite() && g > 0.0 {
                gamma = g;
            }
        }
        let mut k = 0usize;
        while k < dim_us {
            unsafe { *q.add(k) *= gamma };
            k += 1;
        }
        let mut n = 0u32;
        while n < count {
            let slot = ((head + n) % cap) as usize;
            let beta = unsafe { *rho.add(slot) * vec_dot(y_ring.add(slot * dim_us), q, dim) };
            let s = unsafe { s_ring.add(slot * dim_us) };
            let a = unsafe { *alpha.add(slot) };
            let mut k = 0usize;
            while k < dim_us {
                unsafe { *q.add(k) += *s.add(k) * (a - beta) };
                k += 1;
            }
            n += 1;
        }
        let mut k = 0usize;
        while k < dim_us {
            unsafe { *q.add(k) = -*q.add(k) };
            k += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_lbfgs_thread<const CAUTIOUS: bool>(
        pose: usize,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
    ) {
        let Some((c, vecs, aux, mut cur)) = (unsafe {
            opt_begin(
                pose,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                config,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                work_coords,
                work_atom_grads,
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
            )
        }) else {
            return;
        };

        let cfg = c.cfg;
        let dim = c.dim;
        let dim_us = dim as usize;
        let cap = cfg.lbfgs_history;
        let z = vecs;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad = unsafe { vecs.add(2 * dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let direction = unsafe { vecs.add(4 * dim_us) };
        let best_z = unsafe { vecs.add(5 * dim_us) };
        let best_grad = unsafe { vecs.add(6 * dim_us) };
        let s_ring = aux;
        let y_ring = unsafe { aux.add((FD_LBFGS_MAX_HISTORY as usize) * dim_us) };
        let rho = unsafe { aux.add(2 * (FD_LBFGS_MAX_HISTORY as usize) * dim_us) };
        let alpha = unsafe { rho.add(FD_LBFGS_MAX_HISTORY as usize) };
        let mut head = 0u32;
        let mut count = 0u32;

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut line_search_steps = 0u32;
        let status;
        let mut grad_norm: f32;

        loop {
            grad_norm = unsafe { vec_norm(grad, dim) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= cfg.gradient_tolerance {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= cfg.max_iterations {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= cfg.max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            unsafe {
                lbfgs_direction(
                    grad, dim, s_ring, y_ring, rho, alpha, head, count, cap, direction,
                )
            };
            let mut dir_ok = true;
            let mut k = 0usize;
            while k < dim_us {
                if !unsafe { *direction.add(k) }.is_finite() {
                    dir_ok = false;
                }
                k += 1;
            }
            let mut slope = if dir_ok {
                unsafe { vec_dot(grad, direction, dim) }
            } else {
                0.0
            };
            if !dir_ok || !slope.is_finite() || slope >= 0.0 {
                head = 0;
                count = 0;
                let mut k = 0usize;
                while k < dim_us {
                    unsafe { *direction.add(k) = -*grad.add(k) };
                    k += 1;
                }
                slope = unsafe { vec_dot(grad, direction, dim) };
            }
            if !slope.is_finite() || slope >= 0.0 {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }

            let mut step = cfg.initial_step;
            let mut lo = 0.0_f32;
            let mut hi = 0.0_f32;
            let mut has_hi = false;
            let mut accepted = false;
            let mut has_best = false;
            let mut trial = OptEval::default();
            let mut best = OptEval::default();
            let mut ls = 0u32;
            while ls < cfg.max_line_search_steps {
                if step < cfg.min_step || evaluations >= cfg.max_evaluations {
                    break;
                }
                line_search_steps += 1;
                let (chart_ok, any_changed) =
                    unsafe { make_trial(&c, z, direction, step, z_trial) };
                let mut armijo = false;
                if chart_ok && any_changed {
                    evaluations += 1;
                    if let Some(ev) = unsafe { eval_chart_pose(&c, z_trial, grad_trial) } {
                        let bound = cur.total + cfg.armijo_c1 * step * slope;
                        armijo = bound.is_finite() && ev.total <= bound;
                        if armijo {
                            if !CAUTIOUS
                                || unsafe { vec_dot(grad_trial, direction, dim) }
                                    >= cfg.curvature_c2 * slope
                            {
                                trial = ev;
                                accepted = true;
                                break;
                            }
                            if !has_best || ev.total < best.total {
                                has_best = true;
                                best = ev;
                                let mut k = 0usize;
                                while k < dim_us {
                                    unsafe {
                                        *best_z.add(k) = *z_trial.add(k);
                                        *best_grad.add(k) = *grad_trial.add(k);
                                    }
                                    k += 1;
                                }
                            }
                        }
                    }
                }
                if !CAUTIOUS {
                    step *= cfg.backtrack_factor;
                    ls += 1;
                    continue;
                }
                let unchanged = !any_changed && chart_ok;
                if armijo || unchanged {
                    lo = step;
                } else {
                    hi = step;
                    has_hi = true;
                }
                let next = if has_hi {
                    lo + (hi - lo) * 0.5
                } else {
                    min_f32(step * 2.0, cfg.max_step)
                };
                if next == step || (has_hi && (next == lo || next == hi)) {
                    break;
                }
                step = next;
                ls += 1;
            }
            if !accepted && has_best {
                accepted = true;
                trial = best;
                let mut k = 0usize;
                while k < dim_us {
                    unsafe {
                        *z_trial.add(k) = *best_z.add(k);
                        *grad_trial.add(k) = *best_grad.add(k);
                    }
                    k += 1;
                }
            }
            if !accepted {
                status = if evaluations >= cfg.max_evaluations {
                    FD_OPT_MAX_EVALUATIONS
                } else {
                    FD_OPT_LINE_SEARCH_FAILED
                };
                break;
            }

            let s_vec = best_z;
            let y_vec = best_grad;
            let mut k = 0usize;
            while k < dim_us {
                unsafe {
                    *s_vec.add(k) = *z_trial.add(k) - *z.add(k);
                    *y_vec.add(k) = *grad_trial.add(k) - *grad.add(k);
                }
                k += 1;
            }
            let sy = unsafe { vec_dot(s_vec, y_vec, dim) };
            let norm_s = unsafe { vec_norm(s_vec, dim) };
            let floor = if CAUTIOUS {
                cfg.cautious_eps * grad_norm * norm_s * norm_s
            } else {
                1e-7_f32 * norm_s * unsafe { vec_norm(y_vec, dim) }
            };
            let inv = 1.0 / sy;
            if sy.is_finite() && floor.is_finite() && sy > floor && sy > 0.0 && inv.is_finite() {
                let slot = if count == cap {
                    let s = head;
                    head = (head + 1) % cap;
                    s
                } else {
                    let s = (head + count) % cap;
                    count += 1;
                    s
                } as usize;
                let mut k = 0usize;
                while k < dim_us {
                    unsafe {
                        *s_ring.add(slot * dim_us + k) = *s_vec.add(k);
                        *y_ring.add(slot * dim_us + k) = *y_vec.add(k);
                    }
                    k += 1;
                }
                unsafe { *rho.add(slot) = inv };
            }
            let mut k = 0usize;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += 1;
            }
            cur = trial;
            iterations += 1;
        }

        unsafe {
            write_result(
                &c,
                pose,
                z,
                cur,
                grad_norm,
                iterations,
                evaluations,
                line_search_steps,
                status,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_adadelta_thread(
        pose: usize,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
    ) {
        let Some((c, vecs, _aux, mut cur)) = (unsafe {
            opt_begin(
                pose,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                config,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                work_coords,
                work_atom_grads,
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
            )
        }) else {
            return;
        };

        let cfg = c.cfg;
        let dim = c.dim;
        let dim_us = dim as usize;
        let z = vecs;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad = unsafe { vecs.add(2 * dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let delta = unsafe { vecs.add(4 * dim_us) };
        let eg = unsafe { vecs.add(5 * dim_us) };
        let edx = unsafe { vecs.add(6 * dim_us) };
        let best_z = unsafe { vecs.add(7 * dim_us) };
        let rho = cfg.adadelta_rho;
        let eps = cfg.adadelta_eps;

        let mut k = 0usize;
        while k < dim_us {
            unsafe {
                *eg.add(k) = 0.0;
                *edx.add(k) = 0.0;
                *best_z.add(k) = *z.add(k);
            }
            k += 1;
        }

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut status;
        let mut grad_norm = unsafe { vec_norm(grad, dim) };
        let mut best = cur;
        let mut best_norm = grad_norm;

        loop {
            grad_norm = unsafe { vec_norm(grad, dim) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= cfg.gradient_tolerance {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= cfg.max_iterations {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= cfg.max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            let mut overflow = false;
            let mut k = 0usize;
            while k < dim_us {
                let gk = unsafe { *grad.add(k) };
                let eg_k = rho * unsafe { *eg.add(k) } + (1.0 - rho) * gk * gk;
                let edx_k = unsafe { *edx.add(k) };
                unsafe { *eg.add(k) = eg_k };
                if !eg_k.is_finite() || !edx_k.is_finite() {
                    overflow = true;
                }
                unsafe { *delta.add(k) = -float::sqrt_rn_f32((edx_k + eps) / (eg_k + eps)) * gk };
                k += 1;
            }
            if overflow {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            let size = unsafe { vec_norm(delta, dim) };
            if !size.is_finite() {
                status = FD_OPT_LINE_SEARCH_FAILED;
                break;
            }
            if size > cfg.adadelta_max_step_norm {
                let scale = cfg.adadelta_max_step_norm / size;
                let mut k = 0usize;
                while k < dim_us {
                    unsafe { *delta.add(k) *= scale };
                    k += 1;
                }
            }
            let (chart_ok, any_changed) = unsafe { make_trial(&c, z, delta, 1.0, z_trial) };
            if !chart_ok || !any_changed {
                status = FD_OPT_LINE_SEARCH_FAILED;
                break;
            }
            evaluations += 1;
            let Some(trial) = (unsafe { eval_chart_pose(&c, z_trial, grad_trial) }) else {
                status = FD_OPT_LINE_SEARCH_FAILED;
                break;
            };
            let mut k = 0usize;
            while k < dim_us {
                let dk = unsafe { *delta.add(k) };
                let edx_k = rho * unsafe { *edx.add(k) } + (1.0 - rho) * dk * dk;
                unsafe { *edx.add(k) = edx_k };
                if !edx_k.is_finite() {
                    overflow = true;
                }
                k += 1;
            }
            if overflow {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            let mut k = 0usize;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += 1;
            }
            cur = trial;
            iterations += 1;
            let norm = unsafe { vec_norm(grad, dim) };
            if cur.total < best.total || (cur.total == best.total && norm < best_norm) {
                best = cur;
                best_norm = norm;
                let mut k = 0usize;
                while k < dim_us {
                    unsafe { *best_z.add(k) = *z.add(k) };
                    k += 1;
                }
            }
        }

        if status == FD_OPT_CONVERGED && !(best_norm <= cfg.gradient_tolerance) {
            status = FD_OPT_BEST_STATE_NOT_CONVERGED;
        } else if best_norm <= cfg.gradient_tolerance {
            status = FD_OPT_CONVERGED;
        }

        unsafe {
            write_result(
                &c,
                pose,
                best_z,
                best,
                best_norm,
                iterations,
                evaluations,
                0,
                status,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
            );
        }
    }

    #[inline(always)]
    fn warp_sum_f32(mut v: f32) -> f32 {
        let mut offset = 16u32;
        while offset > 0 {
            v += warp::shuffle_xor_f32_sync(u32::MAX, v, offset);
            offset /= 2;
        }
        warp::shuffle_f32_sync(u32::MAX, v, 0)
    }

    #[inline(always)]
    fn warp_max_f32(mut v: f32) -> f32 {
        let mut offset = 16u32;
        while offset > 0 {
            let other = warp::shuffle_xor_f32_sync(u32::MAX, v, offset);
            v = max_f32(v, other);
            offset /= 2;
        }
        warp::shuffle_f32_sync(u32::MAX, v, 0)
    }

    // A block owns exactly one pose and four full warps. The warp variant also
    // serves resident MC, where separate warps can exit at different steps.
    #[inline(always)]
    const fn group_width<const BLOCK: bool>() -> usize {
        if BLOCK { 128 } else { 32 }
    }

    #[inline(always)]
    fn group_sync<const BLOCK: bool>() {
        if BLOCK {
            cuda_device::thread::sync_threads();
        } else {
            warp::sync_mask(u32::MAX);
        }
    }

    #[inline(always)]
    pub(super) fn group_reduce<const BLOCK: bool, const MAX: bool>(value: f32) -> f32 {
        let subtotal = if MAX {
            warp_max_f32(value)
        } else {
            warp_sum_f32(value)
        };
        if !BLOCK {
            return subtotal;
        }
        use cuda_device::{shared::SharedArray, thread};
        static mut PARTIALS: SharedArray<f32, 4> = SharedArray::UNINIT;
        if warp::lane_id() == 0 {
            unsafe {
                PARTIALS[warp::warp_id() as usize] = subtotal;
            }
        }
        thread::sync_threads();
        // All threads read the same four immutable values, in warp order.
        let mut total = unsafe { PARTIALS[0] };
        let mut i = 1;
        while i < 4 {
            let part = unsafe { PARTIALS[i] };
            total = if MAX {
                max_f32(total, part)
            } else {
                total + part
            };
            i += 1;
        }
        thread::sync_threads();
        total
    }

    #[inline(always)]
    fn group_broadcast<const BLOCK: bool>(value: f32) -> f32 {
        if !BLOCK {
            return warp::shuffle_f32_sync(u32::MAX, value, 0);
        }
        use cuda_device::{shared::SharedArray, thread};
        static mut SCALAR: SharedArray<f32, 1> = SharedArray::UNINIT;
        if thread::threadIdx_x() == 0 {
            unsafe {
                SCALAR[0] = value;
            }
        }
        thread::sync_threads();
        let value = unsafe { SCALAR[0] };
        thread::sync_threads();
        value
    }

    #[inline(always)]
    pub(super) fn group_any<const BLOCK: bool>(predicate: bool) -> bool {
        if BLOCK {
            group_reduce::<true, true>(if predicate { 1.0 } else { 0.0 }) != 0.0
        } else {
            warp::any_sync(u32::MAX, predicate)
        }
    }

    #[inline(always)]
    fn group_all<const BLOCK: bool>(predicate: bool) -> bool {
        if BLOCK {
            !group_any::<true>(!predicate)
        } else {
            warp::all_sync(u32::MAX, predicate)
        }
    }

    #[inline(always)]
    unsafe fn vec_dot_group<const BLOCK: bool>(
        a: *const f32,
        b: *const f32,
        dim: u32,
        lane: u32,
    ) -> f32 {
        let sum = if lane == 0 {
            unsafe { vec_dot(a, b, dim) }
        } else {
            0.0_f32
        };
        group_broadcast::<BLOCK>(sum)
    }

    #[inline(always)]
    unsafe fn vec_norm_group<const BLOCK: bool>(v: *const f32, dim: u32, lane: u32) -> f32 {
        let norm = if lane == 0 {
            unsafe { vec_norm(v, dim) }
        } else {
            0.0_f32
        };
        group_broadcast::<BLOCK>(norm)
    }

    #[inline(always)]
    unsafe fn reset_identity_group<const BLOCK: bool>(h: *mut f32, dim: u32, lane: u32) {
        let d = dim as usize;
        let total = d * d;
        let mut idx = lane as usize;
        while idx < total {
            let i = idx / d;
            let j = idx % d;
            unsafe { *h.add(idx) = if i == j { 1.0 } else { 0.0 } };
            idx += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();
    }

    // Specialize at compile time. The ordinary MC and standalone optimizer
    // kernels carry neither a grid pointer nor a runtime policy branch.
    pub(super) trait Correction: Copy {
        const STERIC: bool;
        fn terms(self) -> Option<(*const f32, f32)>;
        #[inline(always)]
        fn log(self) -> Option<SolveLog> {
            None
        }
    }

    impl Correction for () {
        const STERIC: bool = false;

        #[inline(always)]
        fn terms(self) -> Option<(*const f32, f32)> {
            None
        }
    }

    // Step-major storage keeps attempts in controller order. Each lane-zero
    // writer has a disjoint slot, including failed initialization retries.
    #[derive(Clone, Copy)]
    pub(super) struct SolveLog {
        entries: *mut FdStericSolveF32,
        torsions: *mut f32,
    }

    impl SolveLog {
        #[inline(always)]
        unsafe fn clear(self, slot: usize, rows: u32, nt: usize) {
            let mut step = 0;
            while step < rows {
                let index = step as usize * 16 + slot;
                unsafe { *self.entries.add(index) = FdStericSolveF32::default() };
                let mut j = 0;
                while j < nt {
                    unsafe { *self.torsions.add(index * nt + j) = 0.0 };
                    j += 1;
                }
                step += 1;
            }
        }

        #[inline(always)]
        unsafe fn record(
            self,
            slot: usize,
            row: u32,
            proposal: u32,
            accepted: bool,
            summary: FdLocalOptSummaryF32,
            nt: usize,
            trans: *const FdVec3F32,
            quat: *const FdVec4F32,
            torsions: *const f32,
        ) {
            let index = row as usize * 16 + slot;
            let eligible =
                opt_status_is_eligible(summary.status) && summary.total_energy.is_finite();
            let out = unsafe { &mut *self.entries.add(index) };
            out.summary = summary;
            out.proposal = proposal;
            out.kind = if proposal == 0 { 1 } else { 2 };
            out.eligible = eligible as u32;
            out.accepted = accepted as u32;
            if eligible {
                out.translation = unsafe { *trans.add(slot) };
                out.orientation = unsafe { *quat.add(slot) };
                let mut j = 0;
                while j < nt {
                    unsafe { *self.torsions.add(index * nt + j) = *torsions.add(slot * nt + j) };
                    j += 1;
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct StericSlot {
        grid: *const f32,
        delta: f32,
        observations: SolveLog,
    }

    impl StericSlot {
        #[inline(always)]
        pub(super) fn new(
            slot: usize,
            grid: *const f32,
            entries: *mut FdStericSolveF32,
            torsions: *mut f32,
        ) -> Self {
            let lambda = match slot % 4 {
                0 => 1.0_f32,
                1 => 0.8,
                2 => 0.6,
                _ => 0.4,
            };
            Self {
                grid,
                delta: lambda - 1.0,
                observations: SolveLog { entries, torsions },
            }
        }
    }

    impl Correction for StericSlot {
        const STERIC: bool = true;

        #[inline(always)]
        fn log(self) -> Option<SolveLog> {
            if self.observations.entries.is_null() {
                None
            } else {
                Some(self.observations)
            }
        }

        #[inline(always)]
        fn terms(self) -> Option<(*const f32, f32)> {
            if self.delta == 0.0 {
                None
            } else {
                Some((self.grid, self.delta))
            }
        }
    }

    // One owner per endpoint per tile. Use a uniform loop and full masks for
    // all collectives, including tail lanes. Only owners ever index grads.
    #[inline(always)]
    unsafe fn ordered_add(grads: *mut FdVec3F32, atom: u32, x: f32, y: f32, z: f32, lane: u32) {
        let peers = warp::match_any_sync(u32::MAX, atom);
        let owner = atom != u32::MAX && lane == peers.trailing_zeros();
        let mut v = if owner {
            unsafe { *grads.add(atom as usize) }
        } else {
            FdVec3F32::default()
        };
        v.x += x;
        v.y += y;
        v.z += z;
        let mut rest = if owner { peers & (peers - 1) } else { 0 };
        while warp::any_sync(u32::MAX, rest != 0) {
            let src = rest.trailing_zeros() & 31;
            let dx = warp::shuffle_f32_sync(u32::MAX, x, src);
            let dy = warp::shuffle_f32_sync(u32::MAX, y, src);
            let dz = warp::shuffle_f32_sync(u32::MAX, z, src);
            if rest != 0 {
                v.x += dx;
                v.y += dy;
                v.z += dz;
                rest &= rest - 1;
            }
        }
        if owner {
            unsafe { *grads.add(atom as usize) = v };
        }
        warp::sync_mask(u32::MAX);
    }

    /// Per-chain staging planes for deferred ordered pair gradients, as
    /// `3 * num_pairs` floats: all x, then all y, then all z, each indexed by
    /// the tile-major pair index so one lane writes one coalesced word per
    /// plane. A null base keeps the in-loop ordered accumulation.
    #[inline(always)]
    unsafe fn pair_stage_chain(base: *mut f32, chain: usize, num_pairs: u32) -> *mut f32 {
        if base.is_null() {
            core::ptr::null_mut()
        } else {
            // The host allocates `chains * 3 * num_pairs` floats and checks the
            // product before every launch, so this offset stays in that span.
            unsafe { base.add(chain * 3 * num_pairs as usize) }
        }
    }

    /// The block fold's per-atom incident pair list, passed beside `OptCtx`
    /// rather than in it. Warp and MC solves pass the zero-sized `()`, so the
    /// list adds nothing to their context or call interfaces.
    pub(super) trait Incident: Copy {
        /// Null when there is no list; a block evaluation then fails.
        fn list(self) -> *const u32;
    }

    impl Incident for () {
        #[inline(always)]
        fn list(self) -> *const u32 {
            core::ptr::null()
        }
    }

    impl Incident for *const u32 {
        #[inline(always)]
        fn list(self) -> *const u32 {
            self
        }
    }

    /// Deferred ordered staging, passed beside `OptCtx` rather than in it. Only
    /// the resident warp MC entry binds it; other solves pass the zero-sized
    /// `()`, which keeps in-loop accumulation and the serial torsion walk.
    pub(super) trait Staging: Copy {
        /// Null keeps the in-loop pair accumulation.
        fn pair_stage(self) -> *mut f32;
        /// Null keeps the serial torsion walk. Read only while staged.
        fn torsion_plan(self) -> *const u32;
        /// Narrow the pair planes to one chain's span. The plan is shared.
        unsafe fn for_chain(self, chain: usize, num_pairs: u32) -> Self;
    }

    impl Staging for () {
        #[inline(always)]
        fn pair_stage(self) -> *mut f32 {
            core::ptr::null_mut()
        }

        #[inline(always)]
        fn torsion_plan(self) -> *const u32 {
            core::ptr::null()
        }

        #[inline(always)]
        unsafe fn for_chain(self, _chain: usize, _num_pairs: u32) -> Self {}
    }

    #[derive(Clone, Copy)]
    pub(super) struct DeferredStage {
        pub(super) pair_stage: *mut f32,
        pub(super) torsion_plan: *const u32,
    }

    impl Staging for DeferredStage {
        #[inline(always)]
        fn pair_stage(self) -> *mut f32 {
            self.pair_stage
        }

        #[inline(always)]
        fn torsion_plan(self) -> *const u32 {
            self.torsion_plan
        }

        #[inline(always)]
        unsafe fn for_chain(self, chain: usize, num_pairs: u32) -> Self {
            Self {
                pair_stage: unsafe { pair_stage_chain(self.pair_stage, chain, num_pairs) },
                torsion_plan: self.torsion_plan,
            }
        }
    }

    /// Pairs staged in shared memory per block tile: one per thread.
    const BLOCK_PAIR_TILE: usize = group_width::<true>();

    /// First position in `[start, end)` whose pair index is at least `pair`.
    #[inline(always)]
    unsafe fn incident_lower_bound(entries: *const u32, start: u32, end: u32, pair: usize) -> u32 {
        let (mut lo, mut hi) = (start, end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ((unsafe { *entries.add(mid as usize) } >> 1) as usize) < pair {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Fold one atom's entries in the tile starting at `tile_base`, in ascending
    /// pair order. `cursor` must be its first entry at or after `tile_base`.
    /// Returns its first entry past the tile.
    #[inline(always)]
    unsafe fn fold_incident_tile(
        entries: *const u32,
        mut cursor: u32,
        end: u32,
        tile_base: usize,
        tile_grad: &impl Fn(usize) -> (f32, f32, f32),
        g: &mut FdVec3F32,
    ) -> u32 {
        while cursor < end {
            let entry = unsafe { *entries.add(cursor as usize) };
            let slot = (entry >> 1) as usize - tile_base;
            if slot >= BLOCK_PAIR_TILE {
                break;
            }
            let (x, y, z) = tile_grad(slot);
            if entry & 1 == 0 {
                g.x += x;
                g.y += y;
                g.z += z;
            } else {
                g.x -= x;
                g.y -= y;
                g.z -= z;
            }
            cursor += 1;
        }
        cursor
    }

    /// One lane's share of the tiled block fold: atoms `lane + 128 * k`, so each
    /// gradient has a single writer. With at most 128 atoms a lane owns at most
    /// one, held in registers with an advancing cursor until `finish`. Larger
    /// ligands search each owned list per tile and store once per touched tile.
    struct IncidentFold {
        offsets: *const u32,
        entries: *const u32,
        grads: *mut FdVec3F32,
        num_atoms: usize,
        lane: usize,
        cursor: u32,
        end: u32,
        grad: FdVec3F32,
    }

    impl IncidentFold {
        /// # Safety
        /// `incident` holds `num_atoms + 1` offsets and then their entries, and
        /// `grads` holds `num_atoms` initialized gradients.
        #[inline(always)]
        unsafe fn new(
            incident: *const u32,
            grads: *mut FdVec3F32,
            num_atoms: usize,
            lane: usize,
        ) -> Self {
            let mut fold = Self {
                offsets: incident,
                entries: unsafe { incident.add(num_atoms + 1) },
                grads,
                num_atoms,
                lane,
                cursor: 0,
                end: 0,
                grad: FdVec3F32::default(),
            };
            if fold.holds_atom() {
                unsafe {
                    fold.cursor = *incident.add(lane);
                    fold.end = *incident.add(lane + 1);
                    fold.grad = *grads.add(lane);
                }
            }
            fold
        }

        #[inline(always)]
        fn holds_atom(&self) -> bool {
            self.num_atoms <= BLOCK_PAIR_TILE && self.lane < self.num_atoms
        }

        /// # Safety
        /// Call once per tile in ascending order. `tile_grad(slot)` reads the
        /// staged gradient of pair `tile_base + slot`.
        #[inline(always)]
        unsafe fn tile(&mut self, tile_base: usize, tile_grad: impl Fn(usize) -> (f32, f32, f32)) {
            if self.num_atoms <= BLOCK_PAIR_TILE {
                // Lanes without an atom have an empty range.
                self.cursor = unsafe {
                    fold_incident_tile(
                        self.entries,
                        self.cursor,
                        self.end,
                        tile_base,
                        &tile_grad,
                        &mut self.grad,
                    )
                };
                return;
            }
            let mut atom = self.lane;
            while atom < self.num_atoms {
                let start = unsafe { *self.offsets.add(atom) };
                let end = unsafe { *self.offsets.add(atom + 1) };
                let first = unsafe { incident_lower_bound(self.entries, start, end, tile_base) };
                if first < end
                    && ((unsafe { *self.entries.add(first as usize) } >> 1) as usize)
                        < tile_base + BLOCK_PAIR_TILE
                {
                    let mut g = unsafe { *self.grads.add(atom) };
                    unsafe {
                        fold_incident_tile(self.entries, first, end, tile_base, &tile_grad, &mut g);
                        *self.grads.add(atom) = g;
                    }
                }
                atom += BLOCK_PAIR_TILE;
            }
        }

        /// # Safety
        /// Call once, after the last tile.
        #[inline(always)]
        unsafe fn finish(self) {
            if self.holds_atom() {
                unsafe { *self.grads.add(self.lane) = self.grad };
            }
        }
    }

    #[inline(always)]
    unsafe fn eval_chart_pose_group<const BLOCK: bool, C: Correction>(
        correction: C,
        c: &OptCtx,
        lane: u32,
        z: *const f32,
        grad_z: *mut f32,
        staging: impl Staging,
        incident: impl Incident,
    ) -> Option<OptEval> {
        unsafe {
            eval_chart_pose_bounded::<BLOCK, _>(
                correction,
                c,
                lane,
                z,
                grad_z,
                f32::MAX,
                staging,
                incident,
            )
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_chart_pose_bounded<const BLOCK: bool, C: Correction>(
        correction: C,
        c: &OptCtx,
        lane: u32,
        z: *const f32,
        grad_z: *mut f32,
        upper: f32,
        staging: impl Staging,
        incident: impl Incident,
    ) -> Option<OptEval> {
        let na = c.num_atoms as usize;
        let nt = c.num_torsions as usize;
        let np = c.num_pairs as usize;
        let l = lane as usize;

        // `c` is behind a reference in this non-inlined function, and the
        // stores below use raw pointers. Read the context pointers once so
        // the device compiler need not reload them between those stores.
        let atoms = c.atoms;
        let joints = c.joints;
        let moving_atoms = c.moving_atoms;
        let pairs = c.scorer.pairs;
        let theta0 = c.theta0;
        let coords = c.coords;
        let atom_grads = c.atom_grads;

        // 1. Reference coordinates.
        let mut i = l;
        while i < na {
            let a = unsafe { *atoms.add(i) };
            unsafe {
                *coords.add(i) = FdVec3F32 {
                    x: a.ref_x,
                    y: a.ref_y,
                    z: a.ref_z,
                    _pad: 0.0,
                };
            }
            i += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();

        // Private MC OPT-00 flag in the otherwise unused history field.
        let ordered = !BLOCK && !C::STERIC && c.cfg.lbfgs_history & (1 << 30) != 0;
        // Deferred ordered folds: stage every lane's signed triple, keep the
        // energy reduction and the Armijo bound first, then replay the same
        // tiles in the same A-then-B ascending-lane order only if this
        // evaluation survives. A null stage keeps the in-loop accumulation.
        let pair_stage = staging.pair_stage();
        let staged = ordered && !pair_stage.is_null();
        let plan = staging.torsion_plan();

        // 2. Torsions. Only a staged evaluation with a plan walks dependency
        // rounds; otherwise joints run in parent-before-child order with each
        // joint's moving atoms split across the group.
        if staged && plan.is_null() {
            return None;
        }
        // Zero rounds with nonzero nt means a joint has no moving atoms.
        // Preserve its original angle/axis checks via the serial torsion walk.
        let rounds = if staged { unsafe { *plan as usize } } else { 0 };
        if rounds > nt {
            return None;
        }
        if rounds != 0 {
            let items = unsafe { plan.add(1 + nt) };
            let angle_at = |j: usize| unsafe { *theta0.add(j) + *z.add(6 + j) };
            let mut begin = 0usize;
            let mut r = 0usize;
            while r < rounds {
                let end = unsafe { *plan.add(1 + r) } as usize;
                let read =
                    unsafe { torsion_round_read(items, begin, end, l, joints, angle_at, coords) };
                // Lanes may hold different joints, so rejection needs a vote.
                // Every lane, including those without an item, reaches it.
                if !group_all::<BLOCK>(read.is_some()) {
                    return None;
                }
                // Every lane's axis reads precede every write of this round.
                group_sync::<BLOCK>();
                if let Some(Some(rotation)) = read {
                    unsafe { torsion_round_write(items, begin, end, l, rotation, coords) };
                }
                group_sync::<BLOCK>();
                begin = end;
                r += 1;
            }
        } else {
            let mut j = 0usize;
            while j < nt {
                let jt = unsafe { *joints.add(j) };
                let angle = unsafe { *theta0.add(j) + *z.add(6 + j) };
                // Uniform across the group: every lane reads the same joint.
                if let Some(rotation) = unsafe { torsion_rotation(coords, jt, angle) }? {
                    // The child may itself move. Finish every lane's axis reads before writes.
                    group_sync::<BLOCK>();
                    let mut m = l;
                    while m < jt.moving_len as usize {
                        let a_idx =
                            unsafe { *moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                        unsafe { rotate_torsion_atom(coords, a_idx, rotation) };
                        m += group_width::<BLOCK>();
                    }
                    group_sync::<BLOCK>();
                }
                j += 1;
            }
        }

        // 3. Global rigid transformation in fixed local chart.
        let q_delta = unsafe { quat_exp(*z.add(3), *z.add(4), *z.add(5)) }?;
        let mut q = quat_mul(q_delta, c.q0);
        {
            // All Speed51 bounded evaluators round x*w before fusing w*x.
            let a = q_delta;
            let b = c.q0;
            let x = float::fma_rn_f32(a.w, b.x, a.x * b.w);
            let x = float::fma_rn_f32(a.y, b.z, x);
            q.x = float::fma_rn_f32(-a.z, b.y, x);
        }
        if !quat_normalize(&mut q) {
            return None;
        }
        let tx = c.t0.x + unsafe { *z };
        let ty = c.t0.y + unsafe { *z.add(1) };
        let tz = c.t0.z + unsafe { *z.add(2) };
        let piv_wx = c.cfg.pivot_x + tx;
        let piv_wy = c.cfg.pivot_y + ty;
        let piv_wz = c.cfg.pivot_z + tz;
        if !piv_wx.is_finite() || !piv_wy.is_finite() || !piv_wz.is_finite() {
            return None;
        }
        let mut local_ok = true;
        let mut i = l;
        while i < na {
            let ci = unsafe { *coords.add(i) };
            let (rx, ry, rz) = rotate_vec(
                q,
                ci.x - c.cfg.pivot_x,
                ci.y - c.cfg.pivot_y,
                ci.z - c.cfg.pivot_z,
            );
            let wx = rx + piv_wx;
            let wy = ry + piv_wy;
            let wz = rz + piv_wz;
            if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
                local_ok = false;
            }
            unsafe {
                *coords.add(i) = FdVec3F32 {
                    x: wx,
                    y: wy,
                    z: wz,
                    _pad: 0.0,
                };
            }
            i += group_width::<BLOCK>();
        }
        if !group_all::<BLOCK>(local_ok) {
            return None;
        }
        group_sync::<BLOCK>();

        // 4. Grid lookup, box penalty, and intramolecular pairs across warp.
        let mut inter_lane = 0.0_f32;
        let mut repulsion_lane = 0.0_f32;
        let mut box_lane = 0.0_f32;
        let mut viol_lane = 0.0_f32;
        let mut grid_ok = true;
        let mut i = l;
        while i < na {
            let a = unsafe { *atoms.add(i) };
            if a.type_id == FD_NO_XS_TYPE {
                unsafe { *atom_grads.add(i) = FdVec3F32::default() };
            } else {
                let coord = unsafe { *coords.add(i) };
                let (e, p, viol, mut g) =
                    unsafe { atom_eval::<true>(c.scorer.grid, c.scorer.hdr, a, coord) };
                if let Some((grid, delta)) = correction.terms() {
                    let mut header = c.scorer.hdr;
                    header.penalty_stiffness = 0.0;
                    let (r, _, _, dr) = unsafe { atom_eval::<true>(grid, header, a, coord) };
                    repulsion_lane += r;
                    g.x += delta * dr.x;
                    g.y += delta * dr.y;
                    g.z += delta * dr.z;
                }
                if !e.is_finite()
                    || !p.is_finite()
                    || !viol.is_finite()
                    || !g.x.is_finite()
                    || !g.y.is_finite()
                    || !g.z.is_finite()
                {
                    grid_ok = false;
                }
                inter_lane += e;
                box_lane += p;
                if viol > viol_lane {
                    viol_lane = viol;
                }
                unsafe { *atom_grads.add(i) = g };
            }
            i += group_width::<BLOCK>();
        }
        if !group_all::<BLOCK>(grid_ok) {
            return None;
        }
        group_sync::<BLOCK>();

        let mut intra_lane = 0.0_f32;
        let mut pair_ok = true;
        let mut k = l;
        // Block solves with an incident list stage one 128-pair tile at a time
        // and fold it without atomics, in serial pair order per atom. Every
        // lane stays in the loop for both barriers, including partial tails.
        use cuda_device::shared::SharedArray;
        static mut TILE_GX: SharedArray<f32, BLOCK_PAIR_TILE> = SharedArray::UNINIT;
        static mut TILE_GY: SharedArray<f32, BLOCK_PAIR_TILE> = SharedArray::UNINIT;
        static mut TILE_GZ: SharedArray<f32, BLOCK_PAIR_TILE> = SharedArray::UNINIT;
        // A missing mandatory block index must never select unordered scatter.
        if BLOCK && incident.list().is_null() {
            return None;
        }
        let mut fold = if BLOCK {
            Some(unsafe { IncidentFold::new(incident.list(), atom_grads, na, l) })
        } else {
            None
        };
        while (if ordered || fold.is_some() { k - l } else { k }) < np {
            let (mut a, mut b) = (u32::MAX, u32::MAX);
            let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
            if k < np {
                let pair = unsafe { *pairs.add(k) };
                let a_idx = pair.atom_a as usize;
                let b_idx = pair.atom_b as usize;
                let v = unsafe {
                    pair_eval_profile::<true>(
                        *atoms.add(a_idx),
                        *atoms.add(b_idx),
                        *coords.add(a_idx),
                        *coords.add(b_idx),
                        c.scorer.w,
                        c.cfg.profile_id,
                    )
                };
                if v.status != FD_PAIR_OK
                    || !v.energy.is_finite()
                    || !v.grad_x.is_finite()
                    || !v.grad_y.is_finite()
                    || !v.grad_z.is_finite()
                {
                    pair_ok = false;
                } else {
                    intra_lane += v.energy;
                    if fold.is_some() {
                        (gx, gy, gz) = (v.grad_x, v.grad_y, v.grad_z);
                    } else if ordered {
                        // Keep the energy and full-warp participation. An exact
                        // zero vector needs no endpoint owner or gradient write.
                        if v.grad_x != 0.0 || v.grad_y != 0.0 || v.grad_z != 0.0 {
                            (a, b) = (pair.atom_a, pair.atom_b);
                            (gx, gy, gz) = (v.grad_x, v.grad_y, v.grad_z);
                        }
                    } else {
                        unsafe {
                            atomic_add_vec3(atom_grads.add(a_idx), v.grad_x, v.grad_y, v.grad_z);
                            atomic_add_vec3(
                                atom_grads.add(b_idx),
                                -v.grad_x,
                                -v.grad_y,
                                -v.grad_z,
                            );
                        }
                    }
                }
            }
            if let Some(fold) = fold.as_mut() {
                // Tail and failed-pair lanes stage zeros. A failed pair rejects
                // the whole evaluation below.
                unsafe {
                    TILE_GX[l] = gx;
                    TILE_GY[l] = gy;
                    TILE_GZ[l] = gz;
                }
                group_sync::<BLOCK>();
                unsafe {
                    fold.tile(k - l, |slot| (TILE_GX[slot], TILE_GY[slot], TILE_GZ[slot]));
                }
                group_sync::<BLOCK>();
            } else if staged {
                // Masked tail lanes write nothing; every in-range pair writes,
                // including an exact zero triple, so no earlier evaluation's
                // value can survive into the replay below.
                if k < np {
                    unsafe {
                        *pair_stage.add(k) = gx;
                        *pair_stage.add(np + k) = gy;
                        *pair_stage.add(2 * np + k) = gz;
                    }
                }
            } else if ordered {
                unsafe {
                    ordered_add(atom_grads, a, gx, gy, gz, lane);
                    ordered_add(atom_grads, b, -gx, -gy, -gz, lane);
                }
            }
            k += group_width::<BLOCK>();
        }
        if let Some(fold) = fold {
            unsafe { fold.finish() };
        }
        if !group_all::<BLOCK>(pair_ok) {
            return None;
        }
        group_sync::<BLOCK>();

        let mut inter = group_reduce::<BLOCK, false>(inter_lane);
        // Slot identity is warp-uniform. Hard slots take the unmodified reduction.
        if let Some((_, delta)) = correction.terms() {
            inter += delta * group_reduce::<BLOCK, false>(repulsion_lane);
        }
        let intra = group_reduce::<BLOCK, false>(intra_lane);
        let box_pen = group_reduce::<BLOCK, false>(box_lane);
        let max_viol = group_reduce::<BLOCK, true>(viol_lane);
        let total = inter + intra + box_pen;
        if !inter.is_finite() || !intra.is_finite() || !box_pen.is_finite() || !total.is_finite() {
            return None;
        }

        // Both operands are group-uniform. Rejected Armijo trials are still
        // charged, but never need chart gradients. Passing this bound does
        // not imply acceptance: the full derivative must also be valid.
        if !upper.is_finite() || total > upper {
            return None;
        }

        // 4b. Replay the staged ordered folds for a kept evaluation. Tiles run
        // in the same ascending order as the energy pass, first endpoint A for
        // the whole tile and then endpoint B, so each destination atom sees the
        // identical sequence of single-precision additions as the in-loop path.
        // Every lane reads only the slots it wrote, under full-warp masks.
        if staged {
            let mut k = l;
            while k - l < np {
                let (mut a, mut b) = (u32::MAX, u32::MAX);
                let (mut gx, mut gy, mut gz) = (0.0_f32, 0.0_f32, 0.0_f32);
                if k < np {
                    let sx = unsafe { *pair_stage.add(k) };
                    let sy = unsafe { *pair_stage.add(np + k) };
                    let sz = unsafe { *pair_stage.add(2 * np + k) };
                    // Same zero mask as the energy pass: an exact zero triple
                    // elects no endpoint owner and writes no gradient.
                    if sx != 0.0 || sy != 0.0 || sz != 0.0 {
                        let pair = unsafe { *pairs.add(k) };
                        (a, b) = (pair.atom_a, pair.atom_b);
                        (gx, gy, gz) = (sx, sy, sz);
                    }
                }
                unsafe {
                    ordered_add(atom_grads, a, gx, gy, gz, lane);
                    ordered_add(atom_grads, b, -gx, -gy, -gz, lane);
                }
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
        }

        // 5. Project Cartesian gradients into fixed local chart z = (delta_t, phi, eta).
        let (mut gtx_l, mut gty_l, mut gtz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut gwx_l, mut gwy_l, mut gwz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut grad_ok = true;
        let mut i = l;
        while i < na {
            let g = unsafe { *atom_grads.add(i) };
            if !g.x.is_finite() || !g.y.is_finite() || !g.z.is_finite() {
                grad_ok = false;
            }
            gtx_l += g.x;
            gty_l += g.y;
            gtz_l += g.z;
            let ci = unsafe { *coords.add(i) };
            let rx = ci.x - piv_wx;
            let ry = ci.y - piv_wy;
            let rz = ci.z - piv_wz;
            gwx_l += ry * g.z - rz * g.y;
            gwy_l += rz * g.x - rx * g.z;
            gwz_l += rx * g.y - ry * g.x;
            i += group_width::<BLOCK>();
        }
        if !group_all::<BLOCK>(grad_ok) {
            return None;
        }
        let gtx = group_reduce::<BLOCK, false>(gtx_l);
        let gty = group_reduce::<BLOCK, false>(gty_l);
        let gtz = group_reduce::<BLOCK, false>(gtz_l);
        let gwx = group_reduce::<BLOCK, false>(gwx_l);
        let gwy = group_reduce::<BLOCK, false>(gwy_l);
        let gwz = group_reduce::<BLOCK, false>(gwz_l);
        if lane == 0 {
            let (gpx, gpy, gpz) =
                unsafe { j_left_transpose_mul(*z.add(3), *z.add(4), *z.add(5), gwx, gwy, gwz) };
            unsafe {
                *grad_z = gtx;
                *grad_z.add(1) = gty;
                *grad_z.add(2) = gtz;
                *grad_z.add(3) = gpx;
                *grad_z.add(4) = gpy;
                *grad_z.add(5) = gpz;
            }
        }

        let mut j = 0usize;
        while j < nt {
            let jt = unsafe { *joints.add(j) };
            let p = unsafe { *coords.add(jt.parent_atom as usize) };
            let ch = unsafe { *coords.add(jt.child_atom as usize) };
            let ax = ch.x - p.x;
            let ay = ch.y - p.y;
            let az = ch.z - p.z;
            let len = float::sqrt_rn_f32(ax * ax + ay * ay + az * az);
            if !len.is_finite() || len <= 1e-6 {
                return None;
            }
            let inv = 1.0 / len;
            let (ux, uy, uz) = (ax * inv, ay * inv, az * inv);
            let (mut tqx_l, mut tqy_l, mut tqz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut m = l;
            while m < jt.moving_len as usize {
                let a_idx = unsafe { *moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                let ca = unsafe { *coords.add(a_idx) };
                let rx = ca.x - ch.x;
                let ry = ca.y - ch.y;
                let rz = ca.z - ch.z;
                let g = unsafe { *atom_grads.add(a_idx) };
                tqx_l += ry * g.z - rz * g.y;
                tqy_l += rz * g.x - rx * g.z;
                tqz_l += rx * g.y - ry * g.x;
                m += group_width::<BLOCK>();
            }
            let proj = group_reduce::<BLOCK, false>(ux * tqx_l + uy * tqy_l + uz * tqz_l);
            if lane == 0 {
                unsafe { *grad_z.add(6 + j) = proj };
            }
            j += 1;
        }
        group_sync::<BLOCK>();

        let mut gz_ok = true;
        let mut k = l;
        while k < c.dim as usize {
            if !unsafe { *grad_z.add(k) }.is_finite() {
                gz_ok = false;
            }
            k += group_width::<BLOCK>();
        }
        if !group_all::<BLOCK>(gz_ok) {
            return None;
        }

        Some(OptEval {
            inter,
            intra,
            box_pen,
            total,
            viol: max_viol,
        })
    }

    #[inline(always)]
    unsafe fn opt_begin_group<const BLOCK: bool, C: Correction>(
        correction: C,
        pose: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        cfg_val: FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        staging: impl Staging,
        incident: impl Incident,
    ) -> Option<(OptCtx, *mut f32, *mut f32, OptEval)> {
        let dim = 6u32 + num_torsions;
        let dim_us = dim as usize;
        let mut q0 = unsafe { *in_quat.add(pose) };
        let t0 = unsafe { *in_trans.add(pose) };
        let mut c = OptCtx {
            scorer: VinaScorer {
                grid,
                hdr: unsafe { *header },
                pairs,
                w: unsafe { *weights },
            },
            atoms,
            joints,
            moving_atoms,
            cfg: cfg_val,
            t0,
            q0,
            theta0: unsafe { in_torsions.add(pose * (num_torsions as usize)) },
            num_atoms,
            num_torsions,
            num_pairs,
            dim,
            coords,
            atom_grads,
        };
        let vecs = unsafe { work_vecs.add(pose * 8 * dim_us) };
        let aux = unsafe { work_hessian.add(pose * local_opt_aux_stride(dim_us)) };

        if !t0.x.is_finite() || !t0.y.is_finite() || !t0.z.is_finite() || !quat_normalize(&mut q0) {
            if lane == 0 {
                unsafe {
                    write_failure(
                        &c,
                        pose,
                        *in_quat.add(pose),
                        false,
                        0,
                        out_trans,
                        out_quat,
                        out_torsions,
                        out_summary,
                    );
                }
            }
            return None;
        }
        c.q0 = q0;

        let z = vecs;
        let grad = unsafe { vecs.add(2 * dim_us) };
        let mut k = lane as usize;
        while k < dim_us {
            unsafe { *z.add(k) = 0.0 };
            k += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();

        let Some(e0) = (unsafe {
            eval_chart_pose_group::<BLOCK, _>(correction, &c, lane, z, grad, staging, incident)
        }) else {
            if lane == 0 {
                unsafe {
                    write_failure(
                        &c,
                        pose,
                        c.q0,
                        true,
                        1,
                        out_trans,
                        out_quat,
                        out_torsions,
                        out_summary,
                    );
                }
            }
            return None;
        };
        Some((c, vecs, aux, e0))
    }

    #[inline(always)]
    unsafe fn make_trial_group<const BLOCK: bool>(
        c: &OptCtx,
        lane: u32,
        z: *const f32,
        direction: *const f32,
        step: f32,
        z_trial: *mut f32,
    ) -> (bool, bool) {
        let mut local_finite = true;
        let mut local_changed = false;
        let mut k = lane as usize;
        // A rejected chart may leave other lanes reading z_trial[3..6].
        // Order those reads before either a warp or a block retries.
        group_sync::<BLOCK>();
        while k < c.dim as usize {
            let zk = unsafe { *z.add(k) };
            let cand = zk + step * unsafe { *direction.add(k) };
            unsafe { *z_trial.add(k) = cand };
            if !cand.is_finite() {
                local_finite = false;
            }
            if cand != zk {
                local_changed = true;
            }
            k += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();
        let finite = group_all::<BLOCK>(local_finite);
        let any_changed = group_any::<BLOCK>(local_changed);
        if !finite {
            return (false, any_changed);
        }
        let (p3, p4, p5) = unsafe { (*z_trial.add(3), *z_trial.add(4), *z_trial.add(5)) };
        let phi_norm = float::sqrt_rn_f32(p3 * p3 + p4 * p4 + p5 * p5);
        let ok = phi_norm.is_finite() && phi_norm < c.cfg.max_chart_rotation_rad;
        (ok, any_changed)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_bfgs_group<const BLOCK: bool>(
        pose: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        incident: impl Incident,
    ) {
        let atom_offset = pose * num_atoms as usize;
        unsafe {
            // Standalone warp solves keep the in-loop ordered or atomic
            // accumulation. Block solves fold by the incident list.
            run_bfgs_group_cfg::<BLOCK, _>(
                (),
                pose,
                lane,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                *config,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                work_coords.add(atom_offset),
                work_atom_grads.add(atom_offset),
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
                (),
                incident,
            );
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_bfgs_group_cfg<const BLOCK: bool, C: Correction>(
        correction: C,
        pose: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        cfg_val: FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        staging: impl Staging,
        incident: impl Incident,
    ) {
        let Some((c, vecs, hessian, mut cur)) = (unsafe {
            opt_begin_group::<BLOCK, _>(
                correction,
                pose,
                lane,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                cfg_val,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                coords,
                atom_grads,
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
                staging,
                incident,
            )
        }) else {
            return;
        };

        let cfg = c.cfg;
        let dim = c.dim;
        let dim_us = dim as usize;
        let l = lane as usize;
        let z = vecs;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad = unsafe { vecs.add(2 * dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let direction = unsafe { vecs.add(4 * dim_us) };
        let s_vec = unsafe { vecs.add(5 * dim_us) };
        let y_vec = unsafe { vecs.add(6 * dim_us) };
        let hy_vec = unsafe { vecs.add(7 * dim_us) };
        unsafe { reset_identity_group::<BLOCK>(hessian, dim, lane) };

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut line_search_steps = 0u32;
        let status;
        let mut grad_norm: f32;

        loop {
            grad_norm = unsafe { vec_norm_group::<BLOCK>(grad, dim, lane) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= cfg.gradient_tolerance {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= cfg.max_iterations {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= cfg.max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            // direction = -H * grad (parallel across rows i = lane, lane+32, ...)
            let mut local_dir_ok = true;
            let mut i = l;
            while i < dim_us {
                let mut sum = 0.0_f32;
                let row = unsafe { hessian.add(i * dim_us) };
                let mut j = 0usize;
                while j < dim_us {
                    sum += unsafe { *row.add(j) * *grad.add(j) };
                    j += 1;
                }
                let d = -sum;
                unsafe { *direction.add(i) = d };
                if !d.is_finite() {
                    local_dir_ok = false;
                }
                i += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
            let dir_ok = group_all::<BLOCK>(local_dir_ok);

            let mut dir_deriv = if dir_ok {
                unsafe { vec_dot_group::<BLOCK>(grad, direction, dim, lane) }
            } else {
                0.0
            };
            if !dir_ok || !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                unsafe { reset_identity_group::<BLOCK>(hessian, dim, lane) };
                let mut i = l;
                while i < dim_us {
                    unsafe { *direction.add(i) = -*grad.add(i) };
                    i += group_width::<BLOCK>();
                }
                group_sync::<BLOCK>();
                dir_deriv = unsafe { vec_dot_group::<BLOCK>(grad, direction, dim, lane) };
            }
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }

            let mut step = cfg.initial_step;
            let mut accepted = false;
            let mut trial = OptEval::default();
            let mut ls = 0u32;
            while ls < cfg.max_line_search_steps {
                if step < cfg.min_step || evaluations >= cfg.max_evaluations {
                    break;
                }
                line_search_steps += 1;
                let (chart_ok, any_changed) =
                    unsafe { make_trial_group::<BLOCK>(&c, lane, z, direction, step, z_trial) };
                if chart_ok && any_changed {
                    evaluations += 1;
                    let upper = cur.total + cfg.armijo_c1 * step * dir_deriv;
                    if let Some(ev) = unsafe {
                        eval_chart_pose_bounded::<BLOCK, _>(
                            correction, &c, lane, z_trial, grad_trial, upper, staging, incident,
                        )
                    } {
                        trial = ev;
                        accepted = true;
                        break;
                    }
                }
                step *= cfg.backtrack_factor;
                ls += 1;
            }

            if !accepted {
                status = if evaluations >= cfg.max_evaluations {
                    FD_OPT_MAX_EVALUATIONS
                } else {
                    FD_OPT_LINE_SEARCH_FAILED
                };
                break;
            }

            let mut k = l;
            while k < dim_us {
                unsafe {
                    *s_vec.add(k) = *z_trial.add(k) - *z.add(k);
                    *y_vec.add(k) = *grad_trial.add(k) - *grad.add(k);
                }
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();

            let ys = unsafe { vec_dot_group::<BLOCK>(y_vec, s_vec, dim, lane) };
            let norm_s = unsafe { vec_norm_group::<BLOCK>(s_vec, dim, lane) };
            let norm_y = unsafe { vec_norm_group::<BLOCK>(y_vec, dim, lane) };
            let curvature_floor = 1e-7_f32 * norm_s * norm_y;
            if !ys.is_finite() || !curvature_floor.is_finite() || ys <= 0.0 || ys <= curvature_floor
            {
                unsafe { reset_identity_group::<BLOCK>(hessian, dim, lane) };
            } else {
                let mut i = l;
                while i < dim_us {
                    let mut sum = 0.0_f32;
                    let row = unsafe { hessian.add(i * dim_us) };
                    let mut j = 0usize;
                    while j < dim_us {
                        sum += unsafe { *row.add(j) * *y_vec.add(j) };
                        j += 1;
                    }
                    unsafe { *hy_vec.add(i) = sum };
                    i += group_width::<BLOCK>();
                }
                group_sync::<BLOCK>();

                let yhy = unsafe { vec_dot_group::<BLOCK>(y_vec, hy_vec, dim, lane) };
                let coeff = (1.0 + yhy / ys) / ys;
                if !yhy.is_finite() || !coeff.is_finite() {
                    unsafe { reset_identity_group::<BLOCK>(hessian, dim, lane) };
                } else {
                    let mut local_h_finite = true;
                    let total_elems = dim_us * dim_us;
                    let mut idx = l;
                    while idx < total_elems {
                        let i = idx / dim_us;
                        let j = idx % dim_us;
                        let si = unsafe { *s_vec.add(i) };
                        let sj = unsafe { *s_vec.add(j) };
                        let hyi = unsafe { *hy_vec.add(i) };
                        let hyj = unsafe { *hy_vec.add(j) };
                        let updated = unsafe { *hessian.add(idx) } + coeff * si * sj
                            - (hyi * sj + si * hyj) / ys;
                        unsafe { *hessian.add(idx) = updated };
                        if !updated.is_finite() {
                            local_h_finite = false;
                        }
                        idx += group_width::<BLOCK>();
                    }
                    group_sync::<BLOCK>();
                    if !group_all::<BLOCK>(local_h_finite) {
                        unsafe { reset_identity_group::<BLOCK>(hessian, dim, lane) };
                    }
                }
            }

            let mut k = l;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
            cur = trial;
            iterations += 1;
        }

        if lane == 0 {
            unsafe {
                write_result(
                    &c,
                    pose,
                    z,
                    cur,
                    grad_norm,
                    iterations,
                    evaluations,
                    line_search_steps,
                    status,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
            }
        }
    }

    #[inline(always)]
    unsafe fn lbfgs_direction_group<const BLOCK: bool>(
        grad: *const f32,
        dim: u32,
        lane: u32,
        s_ring: *const f32,
        y_ring: *const f32,
        rho: *const f32,
        alpha: *mut f32,
        head: u32,
        count: u32,
        cap: u32,
        q: *mut f32,
    ) {
        let dim_us = dim as usize;
        let l = lane as usize;
        let mut k = l;
        while k < dim_us {
            unsafe { *q.add(k) = *grad.add(k) };
            k += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();

        let mut n = count;
        while n > 0 {
            let slot = ((head + n - 1) % cap) as usize;
            let a = unsafe {
                *rho.add(slot) * vec_dot_group::<BLOCK>(s_ring.add(slot * dim_us), q, dim, lane)
            };
            if lane == 0 {
                unsafe { *alpha.add(slot) = a };
            }
            let y = unsafe { y_ring.add(slot * dim_us) };
            let mut k = l;
            // Order lane zero's q reads before the owner lanes overwrite q.
            if !BLOCK {
                group_sync::<BLOCK>();
            }
            while k < dim_us {
                unsafe { *q.add(k) -= a * *y.add(k) };
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
            n -= 1;
        }

        let mut gamma = 1.0_f32;
        if count > 0 {
            let newest = ((head + count - 1) % cap) as usize;
            let s = unsafe { s_ring.add(newest * dim_us) };
            let y = unsafe { y_ring.add(newest * dim_us) };
            let g = unsafe {
                vec_dot_group::<BLOCK>(s, y, dim, lane) / vec_dot_group::<BLOCK>(y, y, dim, lane)
            };
            if g.is_finite() && g > 0.0 {
                gamma = g;
            }
        }
        let mut k = l;
        while k < dim_us {
            unsafe { *q.add(k) *= gamma };
            k += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();

        let mut n = 0u32;
        while n < count {
            let slot = ((head + n) % cap) as usize;
            let beta = unsafe {
                *rho.add(slot) * vec_dot_group::<BLOCK>(y_ring.add(slot * dim_us), q, dim, lane)
            };
            let s = unsafe { s_ring.add(slot * dim_us) };
            let a = unsafe { *alpha.add(slot) };
            let mut k = l;
            if !BLOCK {
                group_sync::<BLOCK>();
            }
            while k < dim_us {
                unsafe { *q.add(k) += *s.add(k) * (a - beta) };
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
            n += 1;
        }
        let mut k = l;
        while k < dim_us {
            unsafe { *q.add(k) = -*q.add(k) };
            k += group_width::<BLOCK>();
        }
        group_sync::<BLOCK>();
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_lbfgs_group<const BLOCK: bool>(
        pose: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        config: *const FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_coords: *mut FdVec3F32,
        work_atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        incident: impl Incident,
    ) {
        let atom_offset = pose * num_atoms as usize;
        unsafe {
            run_lbfgs_group_cfg::<BLOCK>(
                pose,
                lane,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                *config,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                work_coords.add(atom_offset),
                work_atom_grads.add(atom_offset),
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
                incident,
            );
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_lbfgs_group_cfg<const BLOCK: bool>(
        pose: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        cfg_val: FdLocalOptConfigF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        incident: impl Incident,
    ) {
        let Some((mut c, vecs, aux, mut cur)) = (unsafe {
            // OPT-01 never sets the ordered MC policy bit, so it keeps atomic
            // pair accumulation and stages nothing.
            opt_begin_group::<BLOCK, _>(
                (),
                pose,
                lane,
                grid,
                header,
                atoms,
                joints,
                moving_atoms,
                pairs,
                weights,
                cfg_val,
                in_trans,
                in_quat,
                in_torsions,
                out_trans,
                out_quat,
                out_torsions,
                out_summary,
                coords,
                atom_grads,
                work_vecs,
                work_hessian,
                num_atoms,
                num_torsions,
                num_pairs,
                (),
                incident,
            )
        }) else {
            return;
        };

        let cfg = c.cfg;
        let dim = c.dim;
        let dim_us = dim as usize;
        let l = lane as usize;
        // Bit 31 is set only by the opt-in warp OPT-01 host entry after
        // validating the low bits as an ordinary 1..=7 ring capacity.
        let normalize_first = cfg.lbfgs_history & (1 << 31) != 0;
        // Bit 29 authorizes one boundary-only rotation chart reset per solve.
        let mut may_rechart = !BLOCK && cfg.lbfgs_history & (1 << 29) != 0;
        let cap = cfg.lbfgs_history & !((1 << 31) | (1 << 29));
        let z = vecs;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad = unsafe { vecs.add(2 * dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let direction = unsafe { vecs.add(4 * dim_us) };
        let s_vec = unsafe { vecs.add(5 * dim_us) };
        let y_vec = unsafe { vecs.add(6 * dim_us) };
        let s_ring = aux;
        let y_ring = unsafe { aux.add((FD_LBFGS_MAX_HISTORY as usize) * dim_us) };
        let rho = unsafe { aux.add(2 * (FD_LBFGS_MAX_HISTORY as usize) * dim_us) };
        let alpha = unsafe { rho.add(FD_LBFGS_MAX_HISTORY as usize) };
        let mut head = 0u32;
        let mut count = 0u32;

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut line_search_steps = 0u32;
        let status;
        let mut grad_norm: f32;

        loop {
            grad_norm = unsafe { vec_norm_group::<BLOCK>(grad, dim, lane) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= cfg.gradient_tolerance {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= cfg.max_iterations {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= cfg.max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            // Only a settled iterate can trigger this transition. Preserve the
            // old chart and gradient until a charged replacement succeeds.
            if may_rechart && iterations > 0 && cfg.max_evaluations - evaluations >= 2 {
                let (x, y, zr) = unsafe { (*z.add(3), *z.add(4), *z.add(5)) };
                let angle = float::sqrt_rn_f32(x * x + y * y + zr * zr);
                if angle > 0.0 && angle >= cfg.max_chart_rotation_rad - 0.001 {
                    let Some(delta) = quat_exp(x, y, zr) else {
                        status = FD_OPT_NUMERICAL_FAILURE;
                        break;
                    };
                    let mut rotated = quat_mul(delta, c.q0);
                    if !quat_normalize(&mut rotated) {
                        status = FD_OPT_NUMERICAL_FAILURE;
                        break;
                    }
                    // Translation and torsion coordinates are unchanged. Only
                    // the SO(3) chart changes; do not transport the old ring.
                    let mut k = l;
                    while k < dim_us {
                        unsafe {
                            *z_trial.add(k) = if (3..6).contains(&k) { 0.0 } else { *z.add(k) }
                        };
                        k += group_width::<BLOCK>();
                    }
                    group_sync::<BLOCK>();
                    let old_q = c.q0;
                    c.q0 = rotated;
                    evaluations += 1;
                    let Some(fresh) = (unsafe {
                        eval_chart_pose_group::<BLOCK, _>(
                            (),
                            &c,
                            lane,
                            z_trial,
                            grad_trial,
                            (),
                            incident,
                        )
                    }) else {
                        c.q0 = old_q;
                        status = FD_OPT_NUMERICAL_FAILURE;
                        break;
                    };
                    let mut k = l;
                    while k < dim_us {
                        unsafe {
                            *z.add(k) = *z_trial.add(k);
                            *grad.add(k) = *grad_trial.add(k);
                        }
                        k += group_width::<BLOCK>();
                    }
                    group_sync::<BLOCK>();
                    cur = fresh;
                    head = 0;
                    count = 0;
                    may_rechart = false;
                    continue;
                }
            }
            unsafe {
                lbfgs_direction_group::<BLOCK>(
                    grad, dim, lane, s_ring, y_ring, rho, alpha, head, count, cap, direction,
                );
            }
            let mut local_dir_ok = true;
            let mut k = l;
            while k < dim_us {
                if !unsafe { *direction.add(k) }.is_finite() {
                    local_dir_ok = false;
                }
                k += group_width::<BLOCK>();
            }
            let dir_ok = group_all::<BLOCK>(local_dir_ok);
            let mut slope = if dir_ok {
                unsafe { vec_dot_group::<BLOCK>(grad, direction, dim, lane) }
            } else {
                0.0
            };
            if !dir_ok || !slope.is_finite() || slope >= 0.0 {
                head = 0;
                count = 0;
                let mut k = l;
                // Order lane zero's slope reads before the fallback overwrite.
                if !BLOCK {
                    group_sync::<BLOCK>();
                }
                while k < dim_us {
                    unsafe { *direction.add(k) = -*grad.add(k) };
                    k += group_width::<BLOCK>();
                }
                group_sync::<BLOCK>();
                slope = unsafe { vec_dot_group::<BLOCK>(grad, direction, dim, lane) };
            }
            if !slope.is_finite() || slope >= 0.0 {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }

            // At iteration zero d = -g; reuse its norm. A later history
            // reset must not renormalize or change the evaluation budget.
            let mut step = if normalize_first && iterations == 0 && grad_norm > 1.0 {
                max_f32(cfg.initial_step / grad_norm, cfg.min_step)
            } else {
                cfg.initial_step
            };
            let mut accepted = false;
            let mut trial = OptEval::default();
            let mut ls = 0u32;
            while ls < cfg.max_line_search_steps {
                if step < cfg.min_step || evaluations >= cfg.max_evaluations {
                    break;
                }
                line_search_steps += 1;
                let (chart_ok, any_changed) =
                    unsafe { make_trial_group::<BLOCK>(&c, lane, z, direction, step, z_trial) };
                if chart_ok && any_changed {
                    evaluations += 1;
                    if let Some(ev) = unsafe {
                        eval_chart_pose_group::<BLOCK, _>(
                            (),
                            &c,
                            lane,
                            z_trial,
                            grad_trial,
                            (),
                            incident,
                        )
                    } {
                        let bound = cur.total + cfg.armijo_c1 * step * slope;
                        if bound.is_finite() && ev.total <= bound {
                            trial = ev;
                            accepted = true;
                            break;
                        }
                    }
                }
                step *= cfg.backtrack_factor;
                ls += 1;
            }
            if !accepted {
                status = if evaluations >= cfg.max_evaluations {
                    FD_OPT_MAX_EVALUATIONS
                } else {
                    FD_OPT_LINE_SEARCH_FAILED
                };
                break;
            }

            let mut k = l;
            while k < dim_us {
                unsafe {
                    *s_vec.add(k) = *z_trial.add(k) - *z.add(k);
                    *y_vec.add(k) = *grad_trial.add(k) - *grad.add(k);
                }
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();

            let sy = unsafe { vec_dot_group::<BLOCK>(s_vec, y_vec, dim, lane) };
            let norm_s = unsafe { vec_norm_group::<BLOCK>(s_vec, dim, lane) };
            let norm_y = unsafe { vec_norm_group::<BLOCK>(y_vec, dim, lane) };
            let floor = 1e-7_f32 * norm_s * norm_y;
            let inv = 1.0 / sy;
            if sy.is_finite() && floor.is_finite() && sy > floor && sy > 0.0 && inv.is_finite() {
                let slot = if count == cap {
                    let s = head;
                    head = (head + 1) % cap;
                    s
                } else {
                    let s = (head + count) % cap;
                    count += 1;
                    s
                } as usize;
                let mut k = l;
                while k < dim_us {
                    unsafe {
                        *s_ring.add(slot * dim_us + k) = *s_vec.add(k);
                        *y_ring.add(slot * dim_us + k) = *y_vec.add(k);
                    }
                    k += group_width::<BLOCK>();
                }
                if lane == 0 {
                    unsafe { *rho.add(slot) = inv };
                }
                group_sync::<BLOCK>();
            }

            let mut k = l;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += group_width::<BLOCK>();
            }
            group_sync::<BLOCK>();
            cur = trial;
            iterations += 1;
        }

        if lane == 0 {
            unsafe {
                write_result(
                    &c,
                    pose,
                    z,
                    cur,
                    grad_norm,
                    iterations,
                    evaluations,
                    line_search_steps,
                    status,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                );
            }
        }
    }

    struct Pcg32 {
        state: u64,
        inc: u64,
    }

    impl Pcg32 {
        const MULT: u64 = 6_364_136_223_846_793_005;

        #[inline(always)]
        fn next_u32(&mut self) -> u32 {
            let old = self.state;
            self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc | 1);
            let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
            let rot = (old >> 59) as u32;
            xorshifted.rotate_right(rot)
        }

        #[inline(always)]
        fn next_f32_unit(&mut self) -> f32 {
            const SCALE: f32 = 1.0 / ((1_u32 << 24) as f32);
            ((self.next_u32() >> 8) as f32) * SCALE
        }

        #[inline(always)]
        fn next_f32_open01(&mut self) -> f32 {
            const SCALE: f32 = 1.0 / ((1_u32 << 24) as f32);
            (((self.next_u32() >> 8) as f32) + 0.5) * SCALE
        }

        #[inline(always)]
        fn uniform_range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32_unit()
        }

        #[inline(always)]
        fn uniform_ball(&mut self, radius: f32) -> (f32, f32, f32) {
            let mut tries = 0u32;
            while tries < 64 {
                let x = 2.0 * self.next_f32_unit() - 1.0;
                let y = 2.0 * self.next_f32_unit() - 1.0;
                let z = 2.0 * self.next_f32_unit() - 1.0;
                if x * x + y * y + z * z <= 1.0 {
                    return (x * radius, y * radius, z * radius);
                }
                tries += 1;
            }
            (0.0, 0.0, 0.0)
        }

        #[inline(always)]
        fn uniform_unit_sphere(&mut self) -> (f32, f32, f32) {
            let mut tries = 0u32;
            while tries < 64 {
                let x = 2.0 * self.next_f32_unit() - 1.0;
                let y = 2.0 * self.next_f32_unit() - 1.0;
                let s = x * x + y * y;
                if s > 0.0 && s < 1.0 {
                    let factor = 2.0 * float::sqrt_rn_f32(1.0 - s);
                    return (x * factor, y * factor, 1.0 - 2.0 * s);
                }
                tries += 1;
            }
            (1.0, 0.0, 0.0)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_chain_pose(
        chain: usize,
        nt: usize,
        src_t: *const FdVec3F32,
        src_q: *const FdVec4F32,
        src_tor: *const f32,
        dst_t: *mut FdVec3F32,
        dst_q: *mut FdVec4F32,
        dst_tor: *mut f32,
    ) {
        unsafe {
            *dst_t.add(chain) = *src_t.add(chain);
            *dst_q.add(chain) = *src_q.add(chain);
            let sb = src_tor.add(chain * nt);
            let db = dst_tor.add(chain * nt);
            let mut j = 0usize;
            while j < nt {
                *db.add(j) = *sb.add(j);
                j += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn mutate_chain_pose(
        chain: usize,
        nt: usize,
        mc: &FdMcConfigF32,
        rng: &mut Pcg32,
        cur_t: *const FdVec3F32,
        cur_q: *const FdVec4F32,
        cur_tor: *const f32,
        trial_t: *mut FdVec3F32,
        trial_q: *mut FdVec4F32,
        trial_tor: *mut f32,
    ) {
        let mut t = unsafe { *cur_t.add(chain) };
        let mut q = unsafe { *cur_q.add(chain) };
        let sb = unsafe { cur_tor.add(chain * nt) };
        let db = unsafe { trial_tor.add(chain * nt) };
        let mut j = 0usize;
        while j < nt {
            unsafe { *db.add(j) = *sb.add(j) };
            j += 1;
        }

        let p_t = mc.prob_translation;
        let p_r = mc.prob_rotation;
        let p_tor = if nt > 0 { mc.prob_torsion } else { 0.0 };
        let total = p_t + p_r + p_tor;
        let u = rng.next_f32_unit() * total;
        if u < p_t {
            let (dx, dy, dz) = rng.uniform_ball(mc.translation_step_angstrom);
            t.x += dx;
            t.y += dy;
            t.z += dz;
        } else if u < p_t + p_r {
            let (ax, ay, az) = rng.uniform_unit_sphere();
            let angle = rng.uniform_range(-mc.rotation_step_rad, mc.rotation_step_rad);
            if let Some(q_rot) = quat_exp(ax * angle, ay * angle, az * angle) {
                let mut next_q = quat_mul(q_rot, q);
                if quat_normalize(&mut next_q) {
                    if next_q.w < 0.0 {
                        next_q.w = -next_q.w;
                        next_q.x = -next_q.x;
                        next_q.y = -next_q.y;
                        next_q.z = -next_q.z;
                    }
                    q = next_q;
                }
            }
        } else if nt > 0 {
            let idx = (rng.next_u32() as usize) % nt;
            let delta = rng.uniform_range(-mc.torsion_step_rad, mc.torsion_step_rad);
            let prev = unsafe { *db.add(idx) };
            unsafe { *db.add(idx) = wrap_angle_pi_f32(prev + delta) };
        }

        unsafe {
            *trial_t.add(chain) = t;
            *trial_q.add(chain) = q;
        }
    }

    #[inline(always)]
    fn opt_status_is_eligible(status: u32) -> bool {
        status == FD_OPT_CONVERGED
            || status == FD_OPT_MAX_ITERATIONS
            || status == FD_OPT_MAX_EVALUATIONS
            || status == FD_OPT_BEST_STATE_NOT_CONVERGED
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_opt_for_mc<C: Correction>(
        correction: C,
        chain: usize,
        lane: u32,
        mc: &FdMcConfigF32,
        step_cfg: FdLocalOptConfigF32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        staging: impl Staging,
    ) {
        if !C::STERIC && mc.optimizer_variant == FD_MC_OPT_LBFGS {
            unsafe {
                run_lbfgs_group_cfg::<false>(
                    chain,
                    lane,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    step_cfg,
                    in_trans,
                    in_quat,
                    in_torsions,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                    coords,
                    atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    (),
                );
            }
        } else {
            let _ = FD_MC_OPT_BFGS;
            unsafe {
                run_bfgs_group_cfg::<false, _>(
                    correction,
                    chain,
                    lane,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    step_cfg,
                    in_trans,
                    in_quat,
                    in_torsions,
                    out_trans,
                    out_quat,
                    out_torsions,
                    out_summary,
                    coords,
                    atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    staging,
                    (),
                );
            }
        }
        warp::sync_mask(u32::MAX);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn update_best_from_summary(
        chain: usize,
        nt: usize,
        st: &mut FdMcChainStateF32,
        sum: FdLocalOptSummaryF32,
        feasible: bool,
        step_num: u32,
        trial_out_t: *const FdVec3F32,
        trial_out_q: *const FdVec4F32,
        trial_out_tor: *const f32,
        best_t: *mut FdVec3F32,
        best_q: *mut FdVec4F32,
        best_tor: *mut f32,
    ) {
        let better = st.has_best == 0
            || (feasible && st.best_feasible == 0)
            || ((feasible as u32) == st.best_feasible && sum.total_energy < st.best_total_energy);
        if better {
            unsafe {
                copy_chain_pose(
                    chain,
                    nt,
                    trial_out_t,
                    trial_out_q,
                    trial_out_tor,
                    best_t,
                    best_q,
                    best_tor,
                );
            }
            st.has_best = 1;
            st.best_feasible = u32::from(feasible);
            st.best_total_energy = sum.total_energy;
            st.best_inter_energy = sum.inter_energy;
            st.best_intra_energy = sum.intra_energy;
            st.best_box_penalty = sum.box_penalty;
            st.best_max_box_violation = sum.max_box_violation;
            st.best_step = step_num;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_mc_chunk<const SYNC_AFTER_STATE_LOAD: bool, C: Correction>(
        correction: C,
        chain: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        mc_config: *const FdMcConfigF32,
        chain_states: *mut FdMcChainStateF32,
        cur_trans: *mut FdVec3F32,
        cur_quat: *mut FdVec4F32,
        cur_torsions: *mut f32,
        best_trans: *mut FdVec3F32,
        best_quat: *mut FdVec4F32,
        best_torsions: *mut f32,
        trial_in_trans: *mut FdVec3F32,
        trial_in_quat: *mut FdVec4F32,
        trial_in_torsions: *mut f32,
        trial_out_trans: *mut FdVec3F32,
        trial_out_quat: *mut FdVec4F32,
        trial_out_torsions: *mut f32,
        trial_out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        staging: impl Staging,
    ) {
        let mc = unsafe { *mc_config };
        let nt = num_torsions as usize;
        // Warp-uniform, with disjoint pair planes per chain, and null unless the
        // host bound the deferred ordered staging workspace for this launch.
        let staging = unsafe { staging.for_chain(chain, num_pairs) };

        let mut st = FdMcChainStateF32::default();
        let mut rng = Pcg32 { state: 0, inc: 1 };
        if lane == 0 {
            st = unsafe { *chain_states.add(chain) };
            if let Some(log) = correction.log() {
                unsafe { log.clear(chain, mc.max_init_attempts + mc.chunk_steps, nt) };
            }
            rng.state = st.rng_state;
            rng.inc = st.rng_inc | 1;
        }
        // The four-warp baseline retains this barrier. Lane zero alone uses
        // the loaded state, and the init barrier below publishes trial poses.
        if SYNC_AFTER_STATE_LOAD {
            warp::sync_mask(u32::MAX);
        }

        let mut init_retry = 0u32;
        while init_retry < mc.max_init_attempts {
            let mut try_init = 0u32;
            let mut init_budget = 0u32;
            if lane == 0 && st.initialized == 0 {
                if st.remaining_evals == 0 {
                    st.budget_exhausted = 1;
                } else {
                    try_init = 1;
                    init_budget = if mc.opt.max_evaluations < st.remaining_evals {
                        mc.opt.max_evaluations
                    } else {
                        st.remaining_evals
                    };
                    if init_retry == 0 {
                        unsafe {
                            copy_chain_pose(
                                chain,
                                nt,
                                cur_trans,
                                cur_quat,
                                cur_torsions,
                                trial_in_trans,
                                trial_in_quat,
                                trial_in_torsions,
                            );
                        }
                    } else {
                        unsafe {
                            mutate_chain_pose(
                                chain,
                                nt,
                                &mc,
                                &mut rng,
                                cur_trans,
                                cur_quat,
                                cur_torsions,
                                trial_in_trans,
                                trial_in_quat,
                                trial_in_torsions,
                            );
                        }
                    }
                }
            }
            warp::sync_mask(u32::MAX);
            try_init = warp::shuffle_sync(u32::MAX, try_init, 0);
            if try_init == 0 {
                break;
            }
            init_budget = warp::shuffle_sync(u32::MAX, init_budget, 0);

            let mut step_cfg = mc.opt;
            step_cfg.max_evaluations = init_budget;
            unsafe {
                run_opt_for_mc(
                    correction,
                    chain,
                    lane,
                    &mc,
                    step_cfg,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    trial_in_trans,
                    trial_in_quat,
                    trial_in_torsions,
                    trial_out_trans,
                    trial_out_quat,
                    trial_out_torsions,
                    trial_out_summary,
                    coords,
                    atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    staging,
                );
            }
            if lane == 0 {
                let sum = unsafe { *trial_out_summary.add(chain) };
                let used = sum.evaluations.min(st.remaining_evals);
                st.remaining_evals -= used;
                st.total_evaluations += used;
                st.total_iterations += sum.iterations;
                if opt_status_is_eligible(sum.status) && sum.total_energy.is_finite() {
                    if sum.status == FD_OPT_MAX_ITERATIONS || sum.status == FD_OPT_MAX_EVALUATIONS {
                        st.proposals_truncated_local += 1;
                    }
                    let feasible = sum.max_box_violation <= mc.feasibility_tolerance;
                    if !feasible {
                        st.proposals_infeasible += 1;
                    }
                    unsafe {
                        copy_chain_pose(
                            chain,
                            nt,
                            trial_out_trans,
                            trial_out_quat,
                            trial_out_torsions,
                            cur_trans,
                            cur_quat,
                            cur_torsions,
                        );
                    }
                    st.cur_total_energy = sum.total_energy;
                    st.cur_inter_energy = sum.inter_energy;
                    st.cur_intra_energy = sum.intra_energy;
                    st.cur_box_penalty = sum.box_penalty;
                    st.cur_max_box_violation = sum.max_box_violation;
                    st.cur_grad_norm = sum.gradient_norm;
                    st.initialized = 1;
                    unsafe {
                        update_best_from_summary(
                            chain,
                            nt,
                            &mut st,
                            sum,
                            feasible,
                            0,
                            trial_out_trans,
                            trial_out_quat,
                            trial_out_torsions,
                            best_trans,
                            best_quat,
                            best_torsions,
                        );
                    }
                } else {
                    st.proposals_rejected_local += 1;
                }
                if let Some(log) = correction.log() {
                    unsafe {
                        log.record(
                            chain,
                            init_retry,
                            0,
                            st.initialized == 1,
                            sum,
                            nt,
                            trial_out_trans,
                            trial_out_quat,
                            trial_out_torsions,
                        )
                    };
                }
                if st.remaining_evals == 0 {
                    st.budget_exhausted = 1;
                }
            }
            warp::sync_mask(u32::MAX);
            init_retry += 1;
        }
        if lane == 0 && st.initialized == 0 {
            st.initialized = 2;
        }
        warp::sync_mask(u32::MAX);

        let mut step = 0u32;
        while step < mc.chunk_steps {
            let mut active = 0u32;
            let mut step_budget = 0u32;
            if lane == 0 {
                if st.initialized == 1 && st.remaining_evals > 0 {
                    active = 1;
                    step_budget = if mc.opt.max_evaluations < st.remaining_evals {
                        mc.opt.max_evaluations
                    } else {
                        st.remaining_evals
                    };
                    st.proposals_attempted += 1;
                    st.proposal_index += 1;
                    unsafe {
                        mutate_chain_pose(
                            chain,
                            nt,
                            &mc,
                            &mut rng,
                            cur_trans,
                            cur_quat,
                            cur_torsions,
                            trial_in_trans,
                            trial_in_quat,
                            trial_in_torsions,
                        );
                    }
                } else if st.remaining_evals == 0 {
                    st.budget_exhausted = 1;
                }
            }
            warp::sync_mask(u32::MAX);
            active = warp::shuffle_sync(u32::MAX, active, 0);
            if active == 0 {
                break;
            }
            step_budget = warp::shuffle_sync(u32::MAX, step_budget, 0);

            let mut step_cfg = mc.opt;
            step_cfg.max_evaluations = step_budget;
            unsafe {
                run_opt_for_mc(
                    correction,
                    chain,
                    lane,
                    &mc,
                    step_cfg,
                    grid,
                    header,
                    atoms,
                    joints,
                    moving_atoms,
                    pairs,
                    weights,
                    trial_in_trans,
                    trial_in_quat,
                    trial_in_torsions,
                    trial_out_trans,
                    trial_out_quat,
                    trial_out_torsions,
                    trial_out_summary,
                    coords,
                    atom_grads,
                    work_vecs,
                    work_hessian,
                    num_atoms,
                    num_torsions,
                    num_pairs,
                    staging,
                );
            }

            if lane == 0 {
                let sum = unsafe { *trial_out_summary.add(chain) };
                let used = sum.evaluations.min(st.remaining_evals);
                st.remaining_evals -= used;
                st.total_evaluations += used;
                st.total_iterations += sum.iterations;

                let accepted_before = st.proposals_accepted_mc;
                if !opt_status_is_eligible(sum.status) || !sum.total_energy.is_finite() {
                    st.proposals_rejected_local += 1;
                } else {
                    if sum.status == FD_OPT_MAX_ITERATIONS || sum.status == FD_OPT_MAX_EVALUATIONS {
                        st.proposals_truncated_local += 1;
                    }
                    let feasible = sum.max_box_violation <= mc.feasibility_tolerance;
                    if !feasible {
                        st.proposals_infeasible += 1;
                    }
                    let step_idx = st.proposal_index;
                    unsafe {
                        update_best_from_summary(
                            chain,
                            nt,
                            &mut st,
                            sum,
                            feasible,
                            step_idx,
                            trial_out_trans,
                            trial_out_quat,
                            trial_out_torsions,
                            best_trans,
                            best_quat,
                            best_torsions,
                        );
                    }
                    let delta_e = sum.total_energy - st.cur_total_energy;
                    let accepted = if delta_e <= 0.0 {
                        true
                    } else if mc.temperature_energy <= 0.0 {
                        false
                    } else {
                        let u = rng.next_f32_open01();
                        let exponent = -delta_e / mc.temperature_energy;
                        exponent > -88.0 && u < exp_f32_ptx(exponent)
                    };
                    if accepted {
                        unsafe {
                            copy_chain_pose(
                                chain,
                                nt,
                                trial_out_trans,
                                trial_out_quat,
                                trial_out_torsions,
                                cur_trans,
                                cur_quat,
                                cur_torsions,
                            );
                        }
                        st.cur_total_energy = sum.total_energy;
                        st.cur_inter_energy = sum.inter_energy;
                        st.cur_intra_energy = sum.intra_energy;
                        st.cur_box_penalty = sum.box_penalty;
                        st.cur_max_box_violation = sum.max_box_violation;
                        st.cur_grad_norm = sum.gradient_norm;
                        st.proposals_accepted_mc += 1;
                    } else {
                        st.proposals_rejected_mc += 1;
                    }
                }
                if let Some(log) = correction.log() {
                    unsafe {
                        log.record(
                            chain,
                            mc.max_init_attempts + step,
                            st.proposal_index,
                            st.proposals_accepted_mc != accepted_before,
                            sum,
                            nt,
                            trial_out_trans,
                            trial_out_quat,
                            trial_out_torsions,
                        )
                    };
                }
                if st.remaining_evals == 0 {
                    st.budget_exhausted = 1;
                }
            }
            warp::sync_mask(u32::MAX);
            step += 1;
        }

        if lane == 0 {
            st.rng_state = rng.state;
            st.rng_inc = rng.inc;
            unsafe { *chain_states.add(chain) = st };
        }
    }

    // Compact context for the dedicated ordered OPT00 BFGS warp entry: stores
    // only read-only pointers to uniform structs (header/weights/opt_cfg) plus
    // per-chain pose pointers, avoiding per-thread `.local` struct copies.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Opt00Ctx {
        grid: *const f32,
        header: *const FdGridHeaderF32,
        weights: *const FdVinaWeightsF32,
        opt_cfg: *const FdLocalOptConfigF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        pair_stage: *mut f32,
        torsion_plan: *const u32,
        theta0: *const f32,
        t0: FdVec3F32,
        q0: FdVec4F32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        dim: u32,
    }

    #[inline(never)]
    unsafe fn write_opt00_failure(
        c: &Opt00Ctx,
        chain: usize,
        q_out: FdVec4F32,
        wrap: bool,
        evaluations: u32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
    ) {
        unsafe {
            *out_trans.add(chain) = c.t0;
            *out_quat.add(chain) = q_out;
            let nt = c.num_torsions as usize;
            let mut j = 0usize;
            while j < nt {
                let t = *c.theta0.add(j);
                *out_torsions.add(chain * nt + j) = if wrap { wrap_angle_pi_f32(t) } else { t };
                j += 1;
            }
            *out_summary.add(chain) = FdLocalOptSummaryF32 {
                inter_energy: 0.0,
                intra_energy: 0.0,
                box_penalty: 0.0,
                total_energy: 0.0,
                gradient_norm: 0.0,
                max_box_violation: 0.0,
                iterations: 0,
                evaluations,
                line_search_steps: 0,
                status: FD_OPT_NUMERICAL_FAILURE,
            };
        }
    }

    #[inline(always)]
    fn pair_eval_vina_grad(
        ar: f32,
        af: u32,
        br: f32,
        bf: u32,
        pa: FdVec3F32,
        pb: FdVec3F32,
        w: FdVinaWeightsF32,
        hb_slope: f32,
    ) -> FdPairEvalOutF32 {
        let mut result = FdPairEvalOutF32 {
            energy: 0.0,
            grad_x: 0.0,
            grad_y: 0.0,
            grad_z: 0.0,
            status: FD_PAIR_OK,
            _pad: 0,
        };
        let x = pa.x - pb.x;
        let y = pa.y - pb.y;
        let z = pa.z - pb.z;
        let r2 = x * x + y * y + z * z;
        if !r2.is_finite() {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        let r = float::sqrt_rn_f32(r2);
        if !r.is_finite() {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        if r == 0.0 {
            result.status = FD_PAIR_SINGULAR;
            return result;
        }
        if r < w.cutoff {
            let d = r - ar - br;
            let d2 = d * d;
            if !d.is_finite() || !d2.is_finite() {
                result.status = FD_PAIR_NONFINITE;
                return result;
            }
            let q = d - 3.0;
            let q2 = q * q;
            if !q.is_finite() || !q2.is_finite() {
                result.status = FD_PAIR_NONFINITE;
                return result;
            }
            let g1 = exp_f32_ptx(-4.0 * d2);
            let g2 = exp_f32_ptx(-0.25 * q2);
            let mut e = w.gauss1 * g1 + w.gauss2 * g2;
            let mut deriv = w.gauss1 * (-8.0 * d * g1) + w.gauss2 * (-0.5 * q * g2);
            if d < 0.0 {
                e += w.repulsion * d2;
                deriv += w.repulsion * 2.0 * d;
            }
            if (af & bf & FD_HYDROPHOBIC) != 0 {
                if d <= 0.5 {
                    e += w.hydrophobic;
                } else if d < 1.5 {
                    e += w.hydrophobic * (1.5 - d);
                    deriv -= w.hydrophobic;
                }
            }
            let hbond = ((af & FD_DONOR) != 0 && (bf & FD_ACCEPTOR) != 0)
                || ((bf & FD_DONOR) != 0 && (af & FD_ACCEPTOR) != 0);
            if hbond {
                if d <= -0.7 {
                    e += w.hydrogen_bond;
                } else if d < 0.0 {
                    e += w.hydrogen_bond * (-d / 0.7);
                    deriv -= hb_slope;
                }
            }
            result.energy = e;
            result.grad_x = (x / r) * deriv;
            result.grad_y = (y / r) * deriv;
            result.grad_z = (z / r) * deriv;
        }
        result
    }

    #[inline(never)]
    unsafe fn eval_opt00_bounded(
        c: &Opt00Ctx,
        lane: u32,
        z: *const f32,
        grad_z: *mut f32,
        upper: f32,
    ) -> Option<OptEval> {
        let na = c.num_atoms as usize;
        let nt = c.num_torsions as usize;
        let np = c.num_pairs as usize;
        let l = lane as usize;
        let atoms = c.atoms;
        let joints = c.joints;
        let moving_atoms = c.moving_atoms;
        let pairs = c.pairs;
        let theta0 = c.theta0;
        let coords = c.coords;
        let atom_grads = c.atom_grads;

        // 1. Torsion helpers load whole vectors, including their ABI pad.
        let mut i = l;
        while i < na {
            let a = unsafe { atoms.add(i) };
            let rx = unsafe { (*a).ref_x };
            let ry = unsafe { (*a).ref_y };
            let rz = unsafe { (*a).ref_z };
            unsafe {
                let cp = coords.add(i);
                (*cp).x = rx;
                (*cp).y = ry;
                (*cp).z = rz;
                (*cp)._pad = 0.0;
            }
            i += 32;
        }
        warp::sync_mask(u32::MAX);

        // 2. Torsions (staged dependency rounds; serial fallback when rounds == 0).
        let plan = c.torsion_plan;
        if plan.is_null() {
            return None;
        }
        let rounds = unsafe { *plan as usize };
        if rounds > nt {
            return None;
        }
        if rounds != 0 {
            let items = unsafe { plan.add(1 + nt) };
            let angle_at = |j: usize| unsafe { *theta0.add(j) + *z.add(6 + j) };
            let mut begin = 0usize;
            let mut r = 0usize;
            while r < rounds {
                let end = unsafe { *plan.add(1 + r) } as usize;
                let read =
                    unsafe { torsion_round_read(items, begin, end, l, joints, angle_at, coords) };
                if !warp::all_sync(u32::MAX, read.is_some()) {
                    return None;
                }
                warp::sync_mask(u32::MAX);
                if let Some(Some(rotation)) = read {
                    unsafe { torsion_round_write(items, begin, end, l, rotation, coords) };
                }
                warp::sync_mask(u32::MAX);
                begin = end;
                r += 1;
            }
        } else {
            let mut j = 0usize;
            while j < nt {
                let jt = unsafe { *joints.add(j) };
                let angle = unsafe { *theta0.add(j) + *z.add(6 + j) };
                if let Some(rotation) = unsafe { torsion_rotation(coords, jt, angle) }? {
                    warp::sync_mask(u32::MAX);
                    let mut m = l;
                    while m < jt.moving_len as usize {
                        let a_idx =
                            unsafe { *moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                        unsafe { rotate_torsion_atom(coords, a_idx, rotation) };
                        m += 32;
                    }
                    warp::sync_mask(u32::MAX);
                }
                j += 1;
            }
        }

        // 3. Global rigid transformation in fixed local chart (exact q.x rounding).
        let q_delta = unsafe { quat_exp(*z.add(3), *z.add(4), *z.add(5)) }?;
        let mut q = quat_mul(q_delta, c.q0);
        {
            let a = q_delta;
            let b = c.q0;
            let x = float::fma_rn_f32(a.w, b.x, a.x * b.w);
            let x = float::fma_rn_f32(a.y, b.z, x);
            q.x = float::fma_rn_f32(-a.z, b.y, x);
        }
        if !quat_normalize(&mut q) {
            return None;
        }
        let piv_wx = unsafe { (*c.opt_cfg).pivot_x + (c.t0.x + *z) };
        let piv_wy = unsafe { (*c.opt_cfg).pivot_y + (c.t0.y + *z.add(1)) };
        let piv_wz = unsafe { (*c.opt_cfg).pivot_z + (c.t0.z + *z.add(2)) };
        if !piv_wx.is_finite() || !piv_wy.is_finite() || !piv_wz.is_finite() {
            return None;
        }
        let mut local_ok = true;
        let mut i = l;
        while i < na {
            let cp = unsafe { coords.add(i) };
            let (cx, cy, cz) = unsafe { ((*cp).x, (*cp).y, (*cp).z) };
            let (rx, ry, rz) = rotate_vec(
                q,
                cx - unsafe { (*c.opt_cfg).pivot_x },
                cy - unsafe { (*c.opt_cfg).pivot_y },
                cz - unsafe { (*c.opt_cfg).pivot_z },
            );
            let wx = rx + piv_wx;
            let wy = ry + piv_wy;
            let wz = rz + piv_wz;
            if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
                local_ok = false;
            }
            unsafe {
                (*cp).x = wx;
                (*cp).y = wy;
                (*cp).z = wz;
            }
            i += 32;
        }
        if !warp::all_sync(u32::MAX, local_ok) {
            return None;
        }
        warp::sync_mask(u32::MAX);

        // 4. Grid lookup (read-only cache via ld_nc_f32).
        let mut inter_lane = 0.0_f32;
        let mut box_lane = 0.0_f32;
        let mut viol_lane = 0.0_f32;
        let mut grid_ok = true;
        let mut i = l;
        while i < na {
            let type_id = unsafe { (*atoms.add(i)).type_id };
            let gp = unsafe { atom_grads.add(i) };
            // ordered_add reads the complete gradient, not only x/y/z.
            unsafe { (*gp)._pad = 0.0 };
            if type_id == FD_NO_XS_TYPE {
                unsafe {
                    (*gp).x = 0.0;
                    (*gp).y = 0.0;
                    (*gp).z = 0.0;
                }
            } else {
                let cp = unsafe { coords.add(i) };
                let coord = unsafe {
                    FdVec3F32 {
                        x: (*cp).x,
                        y: (*cp).y,
                        z: (*cp).z,
                        _pad: 0.0,
                    }
                };
                let a = FdLocalOptAtomF32 {
                    type_id,
                    ..FdLocalOptAtomF32::default()
                };
                let (e, p, viol, g) = unsafe { atom_eval::<true>(c.grid, *c.header, a, coord) };
                if !e.is_finite()
                    || !p.is_finite()
                    || !viol.is_finite()
                    || !g.x.is_finite()
                    || !g.y.is_finite()
                    || !g.z.is_finite()
                {
                    grid_ok = false;
                }
                inter_lane += e;
                box_lane += p;
                if viol > viol_lane {
                    viol_lane = viol;
                }
                unsafe {
                    (*gp).x = g.x;
                    (*gp).y = g.y;
                    (*gp).z = g.z;
                }
            }
            i += 32;
        }
        if !warp::all_sync(u32::MAX, grid_ok) {
            return None;
        }
        warp::sync_mask(u32::MAX);

        // 4a. Intra-pair energy + stage gradients.
        // For np <= 1024, lane `tile` holds that tile's nonzero ballot mask in
        // a single register so zero-gradient pairs skip both global stage
        // stores and replay loads, and empty tiles skip ordered_add entirely.
        let pair_stage = c.pair_stage;
        let use_mask = np <= 1024;
        let mut my_nz_mask = 0u32;
        let mut intra_lane = 0.0_f32;
        let mut pair_ok = true;
        // Hot Vina loop with zero ABI calls inside `while k - l < np`.
        // Dispatch restricts this entry to Vina; non-Vina returns None defensively.
        if unsafe { (*c.opt_cfg).profile_id } != crate::abi::FD_PROFILE_VINA
            || (np != 0 && pair_stage.is_null())
        {
            return None;
        }
        let w = unsafe { *c.weights };
        let hb_slope = w.hydrogen_bond / 0.7_f32;
        let mut k = l;
        let mut tile = 0usize;
        while k - l < np {
            let mut nz = false;
            if k < np {
                let pair = unsafe { *pairs.add(k) };
                let a_idx = pair.atom_a as usize;
                let b_idx = pair.atom_b as usize;
                let (ar, af) = unsafe { ((*atoms.add(a_idx)).radius, (*atoms.add(a_idx)).flags) };
                let (br, bf) = unsafe { ((*atoms.add(b_idx)).radius, (*atoms.add(b_idx)).flags) };
                let pa = unsafe {
                    let p = coords.add(a_idx);
                    FdVec3F32 {
                        x: (*p).x,
                        y: (*p).y,
                        z: (*p).z,
                        _pad: 0.0,
                    }
                };
                let pb = unsafe {
                    let p = coords.add(b_idx);
                    FdVec3F32 {
                        x: (*p).x,
                        y: (*p).y,
                        z: (*p).z,
                        _pad: 0.0,
                    }
                };
                let v = pair_eval_vina_grad(ar, af, br, bf, pa, pb, w, hb_slope);
                if v.status != FD_PAIR_OK
                    || !v.energy.is_finite()
                    || !v.grad_x.is_finite()
                    || !v.grad_y.is_finite()
                    || !v.grad_z.is_finite()
                {
                    pair_ok = false;
                } else {
                    intra_lane += v.energy;
                    nz = v.grad_x != 0.0 || v.grad_y != 0.0 || v.grad_z != 0.0;
                    if !use_mask || nz {
                        let (gx, gy, gz) = if nz {
                            (v.grad_x, v.grad_y, v.grad_z)
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        unsafe {
                            *pair_stage.add(k) = gx;
                            *pair_stage.add(np + k) = gy;
                            *pair_stage.add(2 * np + k) = gz;
                        }
                    }
                }
            }
            if use_mask {
                let mask = warp::ballot_sync(u32::MAX, nz);
                if l == tile {
                    my_nz_mask = mask;
                }
            }
            k += 32;
            tile += 1;
        }
        if !warp::all_sync(u32::MAX, pair_ok) {
            return None;
        }
        warp::sync_mask(u32::MAX);

        let inter = warp_sum_f32(inter_lane);
        let intra = warp_sum_f32(intra_lane);
        let box_pen = warp_sum_f32(box_lane);
        let max_viol = warp_max_f32(viol_lane);
        let total = inter + intra + box_pen;
        if !inter.is_finite() || !intra.is_finite() || !box_pen.is_finite() || !total.is_finite() {
            return None;
        }
        if !upper.is_finite() || total > upper {
            return None;
        }

        // 4b. Replay staged ordered folds (A then B, ascending lane order).
        let mut k = l;
        let mut tile = 0usize;
        while k - l < np {
            let tile_mask = if use_mask {
                warp::shuffle_sync(u32::MAX, my_nz_mask, tile as u32)
            } else {
                u32::MAX
            };
            if tile_mask != 0 {
                let (mut a, mut b) = (u32::MAX, u32::MAX);
                let (mut gx, mut gy, mut gz) = (0.0_f32, 0.0_f32, 0.0_f32);
                let lane_active = if use_mask {
                    (tile_mask & (1u32 << lane)) != 0
                } else {
                    k < np
                };
                if lane_active {
                    let sx = unsafe { *pair_stage.add(k) };
                    let sy = unsafe { *pair_stage.add(np + k) };
                    let sz = unsafe { *pair_stage.add(2 * np + k) };
                    if use_mask || sx != 0.0 || sy != 0.0 || sz != 0.0 {
                        let pair = unsafe { *pairs.add(k) };
                        (a, b) = (pair.atom_a, pair.atom_b);
                        (gx, gy, gz) = (sx, sy, sz);
                    }
                }
                unsafe {
                    ordered_add(atom_grads, a, gx, gy, gz, lane);
                    ordered_add(atom_grads, b, -gx, -gy, -gz, lane);
                }
            }
            k += 32;
            tile += 1;
        }
        warp::sync_mask(u32::MAX);

        // 5. Project Cartesian gradients into fixed local chart.
        let (mut gtx_l, mut gty_l, mut gtz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut gwx_l, mut gwy_l, mut gwz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut grad_ok = true;
        let mut i = l;
        while i < na {
            let gp = unsafe { atom_grads.add(i) };
            let (gx, gy, gz) = unsafe { ((*gp).x, (*gp).y, (*gp).z) };
            if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
                grad_ok = false;
            }
            gtx_l += gx;
            gty_l += gy;
            gtz_l += gz;
            let cp = unsafe { coords.add(i) };
            let rx = unsafe { (*cp).x } - piv_wx;
            let ry = unsafe { (*cp).y } - piv_wy;
            let rz = unsafe { (*cp).z } - piv_wz;
            gwx_l += ry * gz - rz * gy;
            gwy_l += rz * gx - rx * gz;
            gwz_l += rx * gy - ry * gx;
            i += 32;
        }
        if !warp::all_sync(u32::MAX, grad_ok) {
            return None;
        }
        let gtx = warp_sum_f32(gtx_l);
        let gty = warp_sum_f32(gty_l);
        let gtz = warp_sum_f32(gtz_l);
        let gwx = warp_sum_f32(gwx_l);
        let gwy = warp_sum_f32(gwy_l);
        let gwz = warp_sum_f32(gwz_l);
        if lane == 0 {
            let (gpx, gpy, gpz) =
                unsafe { j_left_transpose_mul(*z.add(3), *z.add(4), *z.add(5), gwx, gwy, gwz) };
            unsafe {
                *grad_z = gtx;
                *grad_z.add(1) = gty;
                *grad_z.add(2) = gtz;
                *grad_z.add(3) = gpx;
                *grad_z.add(4) = gpy;
                *grad_z.add(5) = gpz;
            }
        }
        let mut j = 0usize;
        while j < nt {
            let jt = unsafe { *joints.add(j) };
            let p = unsafe { coords.add(jt.parent_atom as usize) };
            let ch = unsafe { coords.add(jt.child_atom as usize) };
            let (chx, chy, chz) = unsafe { ((*ch).x, (*ch).y, (*ch).z) };
            let ax = chx - unsafe { (*p).x };
            let ay = chy - unsafe { (*p).y };
            let az = chz - unsafe { (*p).z };
            let len = float::sqrt_rn_f32(ax * ax + ay * ay + az * az);
            if !len.is_finite() || len <= 1e-6 {
                return None;
            }
            let inv = 1.0 / len;
            let (ux, uy, uz) = (ax * inv, ay * inv, az * inv);
            let (mut tqx_l, mut tqy_l, mut tqz_l) = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut m = l;
            while m < jt.moving_len as usize {
                let a_idx = unsafe { *moving_atoms.add(jt.moving_offset as usize + m) } as usize;
                let ca = unsafe { coords.add(a_idx) };
                let rx = unsafe { (*ca).x } - chx;
                let ry = unsafe { (*ca).y } - chy;
                let rz = unsafe { (*ca).z } - chz;
                let g = unsafe { atom_grads.add(a_idx) };
                let (gx, gy, gz) = unsafe { ((*g).x, (*g).y, (*g).z) };
                tqx_l += ry * gz - rz * gy;
                tqy_l += rz * gx - rx * gz;
                tqz_l += rx * gy - ry * gx;
                m += 32;
            }
            let proj = warp_sum_f32(ux * tqx_l + uy * tqy_l + uz * tqz_l);
            if lane == 0 {
                unsafe { *grad_z.add(6 + j) = proj };
            }
            j += 1;
        }
        warp::sync_mask(u32::MAX);

        let mut gz_ok = true;
        let mut k = l;
        while k < c.dim as usize {
            if !unsafe { *grad_z.add(k) }.is_finite() {
                gz_ok = false;
            }
            k += 32;
        }
        if !warp::all_sync(u32::MAX, gz_ok) {
            return None;
        }
        Some(OptEval {
            inter,
            intra,
            box_pen,
            total,
            viol: max_viol,
        })
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_bfgs_opt00_warp(
        c: &mut Opt00Ctx,
        chain: usize,
        lane: u32,
        max_evaluations: u32,
        in_trans: *const FdVec3F32,
        in_quat: *const FdVec4F32,
        in_torsions: *const f32,
        out_trans: *mut FdVec3F32,
        out_quat: *mut FdVec4F32,
        out_torsions: *mut f32,
        out_summary: *mut FdLocalOptSummaryF32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
    ) {
        let dim = c.dim;
        let dim_us = dim as usize;
        let nt = c.num_torsions as usize;
        let l = lane as usize;
        let mut q0 = unsafe { *in_quat.add(chain) };
        let t0 = unsafe { *in_trans.add(chain) };
        let theta0 = unsafe { in_torsions.add(chain * nt) };
        c.t0 = t0;
        c.theta0 = theta0;

        let vecs = unsafe { work_vecs.add(chain * 8 * dim_us) };
        let hessian = unsafe { work_hessian.add(chain * local_opt_aux_stride(dim_us)) };

        if !t0.x.is_finite() || !t0.y.is_finite() || !t0.z.is_finite() || !quat_normalize(&mut q0) {
            if lane == 0 {
                unsafe {
                    write_opt00_failure(
                        c,
                        chain,
                        *in_quat.add(chain),
                        false,
                        0,
                        out_trans,
                        out_quat,
                        out_torsions,
                        out_summary,
                    );
                }
            }
            return;
        }
        c.q0 = q0;

        let z = vecs;
        let grad = unsafe { vecs.add(2 * dim_us) };
        let mut k = l;
        while k < dim_us {
            unsafe { *z.add(k) = 0.0 };
            k += 32;
        }
        warp::sync_mask(u32::MAX);

        let Some(mut cur) = (unsafe { eval_opt00_bounded(c, lane, z, grad, f32::MAX) }) else {
            if lane == 0 {
                unsafe {
                    write_opt00_failure(
                        c,
                        chain,
                        c.q0,
                        true,
                        1,
                        out_trans,
                        out_quat,
                        out_torsions,
                        out_summary,
                    );
                }
            }
            return;
        };

        let cfg_ptr = c.opt_cfg;
        let z_trial = unsafe { vecs.add(dim_us) };
        let grad_trial = unsafe { vecs.add(3 * dim_us) };
        let direction = unsafe { vecs.add(4 * dim_us) };
        let s_vec = unsafe { vecs.add(5 * dim_us) };
        let y_vec = unsafe { vecs.add(6 * dim_us) };
        let hy_vec = unsafe { vecs.add(7 * dim_us) };
        unsafe { reset_identity_group::<false>(hessian, dim, lane) };

        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let mut line_search_steps = 0u32;
        let status;
        let mut grad_norm: f32;

        loop {
            grad_norm = unsafe { vec_norm_group::<false>(grad, dim, lane) };
            if !grad_norm.is_finite() {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }
            if grad_norm <= unsafe { (*cfg_ptr).gradient_tolerance } {
                status = FD_OPT_CONVERGED;
                break;
            }
            if iterations >= unsafe { (*cfg_ptr).max_iterations } {
                status = FD_OPT_MAX_ITERATIONS;
                break;
            }
            if evaluations >= max_evaluations {
                status = FD_OPT_MAX_EVALUATIONS;
                break;
            }

            let mut local_dir_ok = true;
            let mut i = l;
            while i < dim_us {
                let mut sum = 0.0_f32;
                let row = unsafe { hessian.add(i * dim_us) };
                let mut j = 0usize;
                while j < dim_us {
                    sum += unsafe { *row.add(j) * *grad.add(j) };
                    j += 1;
                }
                let d = -sum;
                unsafe { *direction.add(i) = d };
                if !d.is_finite() {
                    local_dir_ok = false;
                }
                i += 32;
            }
            warp::sync_mask(u32::MAX);
            let dir_ok = warp::all_sync(u32::MAX, local_dir_ok);

            let mut dir_deriv = if dir_ok {
                unsafe { vec_dot_group::<false>(grad, direction, dim, lane) }
            } else {
                0.0
            };
            if !dir_ok || !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                unsafe { reset_identity_group::<false>(hessian, dim, lane) };
                let mut i = l;
                while i < dim_us {
                    unsafe { *direction.add(i) = -*grad.add(i) };
                    i += 32;
                }
                warp::sync_mask(u32::MAX);
                dir_deriv = unsafe { vec_dot_group::<false>(grad, direction, dim, lane) };
            }
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                status = FD_OPT_NUMERICAL_FAILURE;
                break;
            }

            let mut step = unsafe { (*cfg_ptr).initial_step };
            let mut accepted = false;
            let mut trial = OptEval::default();
            let mut ls = 0u32;
            while ls < unsafe { (*cfg_ptr).max_line_search_steps } {
                if step < unsafe { (*cfg_ptr).min_step } || evaluations >= max_evaluations {
                    break;
                }
                line_search_steps += 1;
                let mut local_finite = true;
                let mut local_changed = false;
                let mut k = l;
                warp::sync_mask(u32::MAX);
                while k < dim_us {
                    let zk = unsafe { *z.add(k) };
                    let cand = zk + step * unsafe { *direction.add(k) };
                    unsafe { *z_trial.add(k) = cand };
                    if !cand.is_finite() {
                        local_finite = false;
                    }
                    if cand != zk {
                        local_changed = true;
                    }
                    k += 32;
                }
                warp::sync_mask(u32::MAX);
                let finite = warp::all_sync(u32::MAX, local_finite);
                let any_changed = warp::any_sync(u32::MAX, local_changed);
                let chart_ok = if finite {
                    let (p3, p4, p5) =
                        unsafe { (*z_trial.add(3), *z_trial.add(4), *z_trial.add(5)) };
                    let phi_norm = float::sqrt_rn_f32(p3 * p3 + p4 * p4 + p5 * p5);
                    phi_norm.is_finite() && phi_norm < unsafe { (*cfg_ptr).max_chart_rotation_rad }
                } else {
                    false
                };
                if chart_ok && any_changed {
                    evaluations += 1;
                    let upper = cur.total + unsafe { (*cfg_ptr).armijo_c1 } * step * dir_deriv;
                    if let Some(ev) =
                        unsafe { eval_opt00_bounded(c, lane, z_trial, grad_trial, upper) }
                    {
                        trial = ev;
                        accepted = true;
                        break;
                    }
                }
                step *= unsafe { (*cfg_ptr).backtrack_factor };
                ls += 1;
            }
            if !accepted {
                status = if evaluations >= max_evaluations {
                    FD_OPT_MAX_EVALUATIONS
                } else {
                    FD_OPT_LINE_SEARCH_FAILED
                };
                break;
            }

            let mut k = l;
            while k < dim_us {
                unsafe {
                    *s_vec.add(k) = *z_trial.add(k) - *z.add(k);
                    *y_vec.add(k) = *grad_trial.add(k) - *grad.add(k);
                }
                k += 32;
            }
            warp::sync_mask(u32::MAX);

            let ys = unsafe { vec_dot_group::<false>(y_vec, s_vec, dim, lane) };
            let norm_s = unsafe { vec_norm_group::<false>(s_vec, dim, lane) };
            let norm_y = unsafe { vec_norm_group::<false>(y_vec, dim, lane) };
            let curvature_floor = 1e-7_f32 * norm_s * norm_y;
            if !ys.is_finite() || !curvature_floor.is_finite() || ys <= 0.0 || ys <= curvature_floor
            {
                unsafe { reset_identity_group::<false>(hessian, dim, lane) };
            } else {
                let mut i = l;
                while i < dim_us {
                    let mut sum = 0.0_f32;
                    let row = unsafe { hessian.add(i * dim_us) };
                    let mut j = 0usize;
                    while j < dim_us {
                        sum += unsafe { *row.add(j) * *y_vec.add(j) };
                        j += 1;
                    }
                    unsafe { *hy_vec.add(i) = sum };
                    i += 32;
                }
                warp::sync_mask(u32::MAX);
                let yhy = unsafe { vec_dot_group::<false>(y_vec, hy_vec, dim, lane) };
                let coeff = (1.0 + yhy / ys) / ys;
                if !yhy.is_finite() || !coeff.is_finite() {
                    unsafe { reset_identity_group::<false>(hessian, dim, lane) };
                } else {
                    let mut local_h_finite = true;
                    let total_elems = dim_us * dim_us;
                    let mut idx = l;
                    while idx < total_elems {
                        let i = idx / dim_us;
                        let j = idx % dim_us;
                        let si = unsafe { *s_vec.add(i) };
                        let sj = unsafe { *s_vec.add(j) };
                        let hyi = unsafe { *hy_vec.add(i) };
                        let hyj = unsafe { *hy_vec.add(j) };
                        let updated = unsafe { *hessian.add(idx) } + coeff * si * sj
                            - (hyi * sj + si * hyj) / ys;
                        unsafe { *hessian.add(idx) = updated };
                        if !updated.is_finite() {
                            local_h_finite = false;
                        }
                        idx += 32;
                    }
                    warp::sync_mask(u32::MAX);
                    if !warp::all_sync(u32::MAX, local_h_finite) {
                        unsafe { reset_identity_group::<false>(hessian, dim, lane) };
                    }
                }
            }
            let mut k = l;
            while k < dim_us {
                unsafe {
                    *z.add(k) = *z_trial.add(k);
                    *grad.add(k) = *grad_trial.add(k);
                }
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            cur = trial;
            iterations += 1;
        }

        if lane == 0 {
            let mut q = c.q0;
            if let Some(qd) = unsafe { quat_exp(*z.add(3), *z.add(4), *z.add(5)) } {
                let mut q_next = quat_mul(qd, c.q0);
                if quat_normalize(&mut q_next) {
                    q = q_next;
                }
            }
            unsafe {
                *out_trans.add(chain) = FdVec3F32 {
                    x: c.t0.x + *z,
                    y: c.t0.y + *z.add(1),
                    z: c.t0.z + *z.add(2),
                    _pad: 0.0,
                };
                *out_quat.add(chain) = q;
                let db = out_torsions.add(chain * nt);
                let mut j = 0usize;
                while j < nt {
                    *db.add(j) = wrap_angle_pi_f32(*c.theta0.add(j) + *z.add(6 + j));
                    j += 1;
                }
                *out_summary.add(chain) = FdLocalOptSummaryF32 {
                    inter_energy: cur.inter,
                    intra_energy: cur.intra,
                    box_penalty: cur.box_pen,
                    total_energy: cur.total,
                    gradient_norm: grad_norm,
                    max_box_violation: cur.viol,
                    iterations,
                    evaluations,
                    line_search_steps,
                    status,
                };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_mc_chunk_opt00_warp(
        chain: usize,
        lane: u32,
        grid: *const f32,
        header: *const FdGridHeaderF32,
        atoms: *const FdLocalOptAtomF32,
        joints: *const FdTorsionJointU32,
        moving_atoms: *const u32,
        pairs: *const FdIntraPairU32,
        weights: *const FdVinaWeightsF32,
        mc_config: *const FdMcConfigF32,
        chain_states: *mut FdMcChainStateF32,
        cur_trans: *mut FdVec3F32,
        cur_quat: *mut FdVec4F32,
        cur_torsions: *mut f32,
        best_trans: *mut FdVec3F32,
        best_quat: *mut FdVec4F32,
        best_torsions: *mut f32,
        trial_in_trans: *mut FdVec3F32,
        trial_in_quat: *mut FdVec4F32,
        trial_in_torsions: *mut f32,
        trial_out_trans: *mut FdVec3F32,
        trial_out_quat: *mut FdVec4F32,
        trial_out_torsions: *mut f32,
        trial_out_summary: *mut FdLocalOptSummaryF32,
        coords: *mut FdVec3F32,
        atom_grads: *mut FdVec3F32,
        work_vecs: *mut f32,
        work_hessian: *mut f32,
        num_atoms: u32,
        num_torsions: u32,
        num_pairs: u32,
        pair_stage_base: *mut f32,
        torsion_plan: *const u32,
    ) {
        let nt = num_torsions as usize;
        let pair_stage = unsafe { pair_stage_chain(pair_stage_base, chain, num_pairs) };
        let st_ptr = unsafe { chain_states.add(chain) };
        let mut ctx = Opt00Ctx {
            grid,
            header,
            weights,
            opt_cfg: unsafe { core::ptr::addr_of!((*mc_config).opt) },
            atoms,
            joints,
            moving_atoms,
            pairs,
            coords,
            atom_grads,
            pair_stage,
            torsion_plan,
            theta0: core::ptr::null(),
            t0: FdVec3F32::default(),
            q0: FdVec4F32::default(),
            num_atoms,
            num_torsions,
            num_pairs,
            dim: 6u32 + num_torsions,
        };
        let max_init = unsafe { (*mc_config).max_init_attempts };
        let chunk_steps = unsafe { (*mc_config).chunk_steps };
        let max_evals_cfg = unsafe { (*mc_config).opt.max_evaluations };
        let total_slots = max_init + chunk_steps;
        let mut iter = 0u32;
        while iter < total_slots {
            let is_init = iter < max_init;
            let mut active = 0u32;
            let mut step_budget = 0u32;
            if lane == 0 {
                let st = unsafe { &mut *st_ptr };
                if is_init {
                    if st.initialized == 0 {
                        if st.remaining_evals == 0 {
                            st.budget_exhausted = 1;
                        } else {
                            active = 1;
                            step_budget = if max_evals_cfg < st.remaining_evals {
                                max_evals_cfg
                            } else {
                                st.remaining_evals
                            };
                            if iter == 0 {
                                unsafe {
                                    copy_chain_pose(
                                        chain,
                                        nt,
                                        cur_trans,
                                        cur_quat,
                                        cur_torsions,
                                        trial_in_trans,
                                        trial_in_quat,
                                        trial_in_torsions,
                                    );
                                }
                            } else {
                                let mut rng = Pcg32 {
                                    state: st.rng_state,
                                    inc: st.rng_inc | 1,
                                };
                                unsafe {
                                    mutate_chain_pose(
                                        chain,
                                        nt,
                                        &*mc_config,
                                        &mut rng,
                                        cur_trans,
                                        cur_quat,
                                        cur_torsions,
                                        trial_in_trans,
                                        trial_in_quat,
                                        trial_in_torsions,
                                    );
                                }
                                st.rng_state = rng.state;
                                st.rng_inc = rng.inc;
                            }
                        }
                    }
                } else {
                    if st.initialized == 0 {
                        st.initialized = 2;
                    }
                    if st.initialized == 1 && st.remaining_evals > 0 {
                        active = 1;
                        step_budget = if max_evals_cfg < st.remaining_evals {
                            max_evals_cfg
                        } else {
                            st.remaining_evals
                        };
                        st.proposals_attempted += 1;
                        st.proposal_index += 1;
                        let mut rng = Pcg32 {
                            state: st.rng_state,
                            inc: st.rng_inc | 1,
                        };
                        unsafe {
                            mutate_chain_pose(
                                chain,
                                nt,
                                &*mc_config,
                                &mut rng,
                                cur_trans,
                                cur_quat,
                                cur_torsions,
                                trial_in_trans,
                                trial_in_quat,
                                trial_in_torsions,
                            );
                        }
                        st.rng_state = rng.state;
                        st.rng_inc = rng.inc;
                    } else if st.remaining_evals == 0 {
                        st.budget_exhausted = 1;
                    }
                }
            }
            warp::sync_mask(u32::MAX);
            active = warp::shuffle_sync(u32::MAX, active, 0);
            if active == 0 {
                if is_init {
                    iter = max_init;
                    continue;
                }
                break;
            }
            step_budget = warp::shuffle_sync(u32::MAX, step_budget, 0);

            unsafe {
                run_bfgs_opt00_warp(
                    &mut ctx,
                    chain,
                    lane,
                    step_budget,
                    trial_in_trans,
                    trial_in_quat,
                    trial_in_torsions,
                    trial_out_trans,
                    trial_out_quat,
                    trial_out_torsions,
                    trial_out_summary,
                    work_vecs,
                    work_hessian,
                );
            }
            warp::sync_mask(u32::MAX);

            if lane == 0 {
                let st = unsafe { &mut *st_ptr };
                let sum = unsafe { *trial_out_summary.add(chain) };
                let used = sum.evaluations.min(st.remaining_evals);
                st.remaining_evals -= used;
                st.total_evaluations += used;
                st.total_iterations += sum.iterations;
                let feas_tol = unsafe { (*mc_config).feasibility_tolerance };
                if !opt_status_is_eligible(sum.status) || !sum.total_energy.is_finite() {
                    st.proposals_rejected_local += 1;
                } else {
                    if sum.status == FD_OPT_MAX_ITERATIONS || sum.status == FD_OPT_MAX_EVALUATIONS {
                        st.proposals_truncated_local += 1;
                    }
                    let feasible = sum.max_box_violation <= feas_tol;
                    if !feasible {
                        st.proposals_infeasible += 1;
                    }
                    if is_init {
                        unsafe {
                            copy_chain_pose(
                                chain,
                                nt,
                                trial_out_trans,
                                trial_out_quat,
                                trial_out_torsions,
                                cur_trans,
                                cur_quat,
                                cur_torsions,
                            );
                        }
                        st.cur_total_energy = sum.total_energy;
                        st.cur_inter_energy = sum.inter_energy;
                        st.cur_intra_energy = sum.intra_energy;
                        st.cur_box_penalty = sum.box_penalty;
                        st.cur_max_box_violation = sum.max_box_violation;
                        st.cur_grad_norm = sum.gradient_norm;
                        st.initialized = 1;
                        unsafe {
                            update_best_from_summary(
                                chain,
                                nt,
                                st,
                                sum,
                                feasible,
                                0,
                                trial_out_trans,
                                trial_out_quat,
                                trial_out_torsions,
                                best_trans,
                                best_quat,
                                best_torsions,
                            );
                        }
                    } else {
                        let step_idx = st.proposal_index;
                        unsafe {
                            update_best_from_summary(
                                chain,
                                nt,
                                st,
                                sum,
                                feasible,
                                step_idx,
                                trial_out_trans,
                                trial_out_quat,
                                trial_out_torsions,
                                best_trans,
                                best_quat,
                                best_torsions,
                            );
                        }
                        let temp_e = unsafe { (*mc_config).temperature_energy };
                        let delta_e = sum.total_energy - st.cur_total_energy;
                        let accepted = if delta_e <= 0.0 {
                            true
                        } else if temp_e <= 0.0 {
                            false
                        } else {
                            let mut rng = Pcg32 {
                                state: st.rng_state,
                                inc: st.rng_inc | 1,
                            };
                            let u = rng.next_f32_open01();
                            st.rng_state = rng.state;
                            st.rng_inc = rng.inc;
                            let exponent = -delta_e / temp_e;
                            exponent > -88.0 && u < exp_f32_ptx(exponent)
                        };
                        if accepted {
                            unsafe {
                                copy_chain_pose(
                                    chain,
                                    nt,
                                    trial_out_trans,
                                    trial_out_quat,
                                    trial_out_torsions,
                                    cur_trans,
                                    cur_quat,
                                    cur_torsions,
                                );
                            }
                            st.cur_total_energy = sum.total_energy;
                            st.cur_inter_energy = sum.inter_energy;
                            st.cur_intra_energy = sum.intra_energy;
                            st.cur_box_penalty = sum.box_penalty;
                            st.cur_max_box_violation = sum.max_box_violation;
                            st.cur_grad_norm = sum.gradient_norm;
                            st.proposals_accepted_mc += 1;
                        } else {
                            st.proposals_rejected_mc += 1;
                        }
                    }
                }
                if st.remaining_evals == 0 {
                    st.budget_exhausted = 1;
                }
            }
            warp::sync_mask(u32::MAX);
            iter += 1;
        }
        if lane == 0 {
            let st = unsafe { &mut *st_ptr };
            if st.initialized == 0 {
                st.initialized = 2;
            }
            st.rng_inc |= 1;
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn sincos_and_wrap_match_std() {
            for i in -200..=200 {
                let x = (i as f32) * 0.137;
                let (gs, gc) = sincos_f32(x);
                let (ws, wc) = f64::from(x).sin_cos();
                assert!((f64::from(gs) - ws).abs() < 1e-6, "sin({x}): {gs} vs {ws}");
                assert!((f64::from(gc) - wc).abs() < 1e-6, "cos({x}): {gc} vs {wc}");
            }
            assert!(
                (wrap_angle_pi_f32(3.5 * core::f32::consts::PI) + 0.5 * core::f32::consts::PI)
                    .abs()
                    < 1e-6
            );
            assert_eq!(
                wrap_angle_pi_f32(-core::f32::consts::PI),
                core::f32::consts::PI
            );
        }

        #[test]
        fn pcg32_unit_open01_and_ball_bounds() {
            let mut rng = Pcg32 {
                state: 0x1234_5678_9abc_def0,
                inc: 0x0fed_cba9_8765_4321 | 1,
            };
            for _ in 0..1024 {
                let u = rng.next_f32_unit();
                assert!((0.0..1.0).contains(&u), "unit out of range: {u}");
                let o = rng.next_f32_open01();
                assert!(o > 0.0 && o < 1.0, "open01 out of range: {o}");
                let (bx, by, bz) = rng.uniform_ball(2.0);
                let r2 = bx * bx + by * by + bz * bz;
                assert!(r2 <= 4.0 + 1e-5, "ball sample out of radius: r2={r2}");
            }
        }

        // Deferred ordered pair staging: a null base must stay null for every
        // chain, and each chain owns one disjoint `3 * num_pairs` span.
        #[test]
        fn deferred_pair_stage_spans_are_disjoint_and_null_safe() {
            for (chain, pairs) in [(0usize, 0u32), (7, 0), (0, 1), (3, 256), (1023, 300)] {
                assert!(unsafe { pair_stage_chain(core::ptr::null_mut(), chain, pairs) }.is_null());
            }
            let chains = 5usize;
            let np = 7u32;
            let mut backing = std::vec![0.0_f32; chains * 3 * np as usize];
            let base = backing.as_mut_ptr();
            let mut seen = std::vec![0u32; backing.len()];
            for chain in 0..chains {
                let stage = unsafe { pair_stage_chain(base, chain, np) };
                let offset = (stage as usize - base as usize) / size_of::<f32>();
                assert_eq!(offset, chain * 3 * np as usize);
                // Lane-strided tile walk, exactly as the evaluator indexes it.
                for lane in 0..32usize {
                    let mut k = lane;
                    while k.wrapping_sub(lane) < np as usize {
                        if k < np as usize {
                            for plane in 0..3usize {
                                let idx = offset + plane * np as usize + k;
                                assert!(idx < seen.len(), "pair stage index {idx} out of span");
                                seen[idx] += 1;
                            }
                        }
                        k += 32;
                    }
                }
            }
            // Every float is written exactly once per evaluation: no lane
            // collision, no untouched slot that a replay could read stale.
            assert!(seen.iter().all(|&count| count == 1));
        }

        // Drives the device's per-lane read and write phases, all lanes reading
        // before any lane writes, as the round barriers enforce.
        unsafe fn walk_torsion_plan(
            plan: &[u32],
            joints: &[FdTorsionJointU32],
            angles: &[f32],
            coords: *mut FdVec3F32,
        ) -> Option<()> {
            let items = unsafe { plan.as_ptr().add(1 + joints.len()) };
            let mut begin = 0usize;
            for r in 0..plan[0] as usize {
                let end = plan[1 + r] as usize;
                let reads: [_; 32] = core::array::from_fn(|lane| unsafe {
                    let angle_at = |j: usize| angles[j];
                    torsion_round_read(items, begin, end, lane, joints.as_ptr(), angle_at, coords)
                });
                if reads.iter().any(Option::is_none) {
                    return None;
                }
                for (lane, read) in reads.into_iter().enumerate() {
                    if let Some(Some(rotation)) = read {
                        unsafe { torsion_round_write(items, begin, end, lane, rotation, coords) };
                    }
                }
                begin = end;
            }
            Some(())
        }

        #[test]
        fn torsion_plan_rounds_match_serial_walk_bitwise() {
            let na = 80usize;
            let atoms: std::vec::Vec<_> = (0..na)
                .map(|i| FdLocalOptAtomF32 {
                    ref_x: i as f32 * 0.91 - 7.0,
                    ref_y: ((i * i) % 17) as f32 * 0.43,
                    ref_z: if i % 5 == 0 { -0.0 } else { (i % 7) as f32 },
                    ..Default::default()
                })
                .collect();
            // (parent, child, moving atoms, round). Joint 0 exceeds one warp and
            // moves its own child; joints 2 and 3 fill a round with 32 items.
            let spec: [(u32, u32, core::ops::Range<u32>, usize); 6] = [
                (0, 1, 1..71, 0),
                (0, 75, 75..78, 1),
                (1, 2, 2..21, 2),
                (1, 30, 30..43, 2),
                (2, 3, 3..11, 3),
                (30, 31, 31..36, 3),
            ];
            let mut joints = std::vec::Vec::new();
            let mut moving = std::vec::Vec::new();
            for (parent_atom, child_atom, moved, _) in spec.clone() {
                joints.push(FdTorsionJointU32 {
                    parent_atom,
                    child_atom,
                    moving_offset: moving.len() as u32,
                    moving_len: moved.len() as u32,
                });
                moving.extend(moved);
            }
            let nt = joints.len();
            let mut plan = std::vec![0u32; 1 + nt];
            plan[0] = 4;
            let mut end = 0u32;
            for round in 0..4usize {
                for (j, joint) in spec.iter().enumerate() {
                    if joint.3 == round {
                        for atom in joint.2.clone() {
                            plan.extend([j as u32, atom]);
                            end += 1;
                        }
                    }
                }
                plan[1 + round] = end;
            }
            assert_eq!(plan.len(), 1 + nt + 2 * moving.len());

            let reference: std::vec::Vec<_> = atoms
                .iter()
                .map(|a| FdVec3F32 {
                    x: a.ref_x,
                    y: a.ref_y,
                    z: a.ref_z,
                    _pad: 0.0,
                })
                .collect();
            let bits = |coords: std::vec::Vec<FdVec3F32>| {
                coords
                    .iter()
                    .map(|c| [c.x.to_bits(), c.y.to_bits(), c.z.to_bits()])
                    .collect::<std::vec::Vec<_>>()
            };
            let serial = |angles: &[f32]| {
                let mut coords = reference.clone();
                unsafe {
                    build_torsioned_coords(
                        atoms.as_ptr(),
                        joints.as_ptr(),
                        moving.as_ptr(),
                        na,
                        nt,
                        |j| angles[j],
                        coords.as_mut_ptr(),
                    )
                }
                .map(|()| bits(coords))
            };
            let leveled = |angles: &[f32]| {
                let mut coords = reference.clone();
                unsafe { walk_torsion_plan(&plan, &joints, angles, coords.as_mut_ptr()) }
                    .map(|()| bits(coords))
            };
            for angles in [
                [0.7, -1.1, 2.3, -0.4, 3.1, 0.05],
                [0.0, 1.0, -0.0, 0.9, 0.0, -2.0],
                [-0.0; 6],
            ] {
                let expected = serial(&angles);
                assert!(expected.is_some());
                assert_eq!(leveled(&angles), expected);
            }
            // One bad joint rejects, wherever its lanes sit in the round.
            for bad in 0..nt {
                for value in [f32::NAN, f32::INFINITY] {
                    let mut angles = [0.3_f32; 6];
                    angles[bad] = value;
                    assert!(serial(&angles).is_none());
                    assert!(leveled(&angles).is_none());
                }
            }
        }

        #[test]
        fn torsion_axis_is_checked_only_for_nonzero_angles() {
            let coords = [FdVec3F32::default(); 2];
            let jt = FdTorsionJointU32 {
                parent_atom: 0,
                child_atom: 1,
                moving_offset: 0,
                moving_len: 1,
            };
            for zero in [0.0_f32, -0.0] {
                let read = unsafe { torsion_rotation(coords.as_ptr(), jt, zero) };
                assert!(matches!(read, Some(None)));
            }
            assert!(unsafe { torsion_rotation(coords.as_ptr(), jt, 0.5) }.is_none());
        }

        // The tiled block fold must reproduce the serial pair loop bit for bit,
        // on both the resident-cursor and the multi-atom ownership paths.
        #[test]
        fn incident_tile_fold_matches_serial_pair_order() {
            // Mixed magnitudes and signed zeros make any reordering visible.
            fn value(i: usize) -> f32 {
                const V: [f32; 7] = [1.0e8, -1.0e8, 1.25, -0.0, 0.0, 3.0e-7, -7.5];
                V[i % V.len()] * (1.0 + (i % 11) as f32 * 0.125)
            }
            let shapes = [
                (2usize, 0usize),
                (2, 1),
                (9, 127),
                (31, 128),
                (64, 129),
                (128, 1000),
                (129, 1000),
                (300, 257),
                (400, 4000),
            ];
            for (na, np) in shapes {
                let pairs: std::vec::Vec<(usize, usize)> = (0..np)
                    .map(|k| {
                        // Atom 0 is a hub so some lists span many tiles.
                        let a = if k % 3 == 0 { 0 } else { (k * 7 + 3) % na };
                        let b = (a + 1 + k * 5 % (na - 1)) % na;
                        (a, b)
                    })
                    .collect();
                let mut lists = std::vec![std::vec::Vec::new(); na];
                for (k, &(a, b)) in pairs.iter().enumerate() {
                    lists[a].push((k as u32) << 1);
                    lists[b].push(((k as u32) << 1) | 1);
                }
                let mut incident = std::vec![0u32];
                let mut end = 0u32;
                for list in &lists {
                    end += list.len() as u32;
                    incident.push(end);
                }
                for list in &lists {
                    incident.extend_from_slice(list);
                }
                assert_eq!(incident.len(), na + 1 + 2 * np);

                let initial: std::vec::Vec<FdVec3F32> = (0..na)
                    .map(|i| FdVec3F32 {
                        x: value(i + 3),
                        y: -0.0,
                        z: value(i + 1),
                        _pad: i as f32 + 0.5,
                    })
                    .collect();
                let grad = |k: usize| (value(k), value(k + 2), value(k * 3 + 1));

                let mut serial = initial.clone();
                for (k, &(a, b)) in pairs.iter().enumerate() {
                    let (x, y, z) = grad(k);
                    serial[a].x += x;
                    serial[a].y += y;
                    serial[a].z += z;
                    serial[b].x += -x;
                    serial[b].y += -y;
                    serial[b].z += -z;
                }

                let mut tiled = initial.clone();
                let grads = tiled.as_mut_ptr();
                let mut lanes: std::vec::Vec<_> = (0..BLOCK_PAIR_TILE)
                    .map(|lane| unsafe { IncidentFold::new(incident.as_ptr(), grads, na, lane) })
                    .collect();
                let mut base = 0;
                while base < np {
                    let mut stage = [(0.0_f32, 0.0_f32, 0.0_f32); BLOCK_PAIR_TILE];
                    for (slot, staged) in stage.iter_mut().enumerate().take(np - base) {
                        *staged = grad(base + slot);
                    }
                    for fold in &mut lanes {
                        unsafe { fold.tile(base, |slot| stage[slot]) };
                    }
                    base += BLOCK_PAIR_TILE;
                }
                for fold in lanes {
                    unsafe { fold.finish() };
                }
                let bits = |v: &FdVec3F32| [v.x, v.y, v.z, v._pad].map(f32::to_bits);
                for atom in 0..na {
                    assert_eq!(
                        bits(&tiled[atom]),
                        bits(&serial[atom]),
                        "na={na} np={np} atom={atom}"
                    );
                }
            }
        }
    }
}
