//! Fixed-parameter FerrumScore S0 physical terms and ligand Cartesian derivatives.
use super::abi::{FD_PAIR_NONFINITE, FD_PAIR_SINGULAR};
use super::ferrum_abi::{AtomResult, Neighbor, PoseConfig, PoseRow, Site};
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
fn add_pair<const INTER: bool, const GRAD: bool>(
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
    let mut derivative = 0.0;
    if GRAD {
        derivative = ds * (rep + att) - s * r / softened * (12.0 * rep + 6.0 * att);
    }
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
            let (b, db) = quintic(r, safe, safe + 0.5);
            sum.terms[2] += 10.0 * penetration * penetration * b;
            if GRAD {
                let sigmoid = if z >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                };
                derivative +=
                    10.0 * penetration * penetration * db - 20.0 * penetration * sigmoid * b;
            }
        }
    }
    if GRAD {
        sum.gradient[0] += dx * (derivative / r);
        sum.gradient[1] += dy * (derivative / r);
        sum.gradient[2] += dz * (derivative / r);
    }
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
    let sum = unsafe {
        physical_row::<true>(receptor, ligand, offsets, neighbors, *receptor_count, i, i)
    };
    if thread::threadIdx_x() == 0 {
        unsafe { *outputs.add(i) = sum };
    }
}

#[inline(always)]
pub(super) unsafe fn physical_row<const GRAD: bool>(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    count: u32,
    q: usize,
    i: usize,
) -> AtomResult {
    let lane = thread::threadIdx_x() as usize;
    let a = unsafe { *ligand.add(q) };
    let mut sum = AtomResult {
        terms: [0.0; 5],
        gradient: [0.0; 3],
        status: 0,
    };
    let mut j = lane;
    let count = count as usize;
    while j < count {
        add_pair::<true, GRAD>(a, unsafe { *receptor.add(j) }, 1.0, true, &mut sum);
        j += 128;
    }
    let end = unsafe { *offsets.add(i + 1) } as usize;
    j = unsafe { *offsets.add(i) } as usize + lane;
    while j < end {
        let edge = unsafe { *neighbors.add(j) };
        let other = edge.atom as usize;
        add_pair::<false, GRAD>(
            a,
            unsafe { *ligand.add(q - i + other) },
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
    while GRAD && axis < 3 {
        sum.gradient[axis] = local_opt::group_reduce::<true, false>(sum.gradient[axis]);
        axis += 1;
    }
    let singular = local_opt::group_any::<true>((sum.status & FD_PAIR_SINGULAR) != 0);
    let nonfinite = local_opt::group_any::<true>((sum.status & FD_PAIR_NONFINITE) != 0);
    sum.status = u32::from(singular) * FD_PAIR_SINGULAR | u32::from(nonfinite) * FD_PAIR_NONFINITE;
    sum
}

#[inline(always)]
unsafe fn pose_row<const GRAD: bool>(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    config: *const PoseConfig,
    outputs: *mut PoseRow,
    rows: u32,
) {
    let q = thread::blockIdx_x() as usize;
    if q >= rows as usize {
        return;
    }
    let config = unsafe { *config };
    let i = q % config.atoms as usize;
    let physical = unsafe {
        physical_row::<GRAD>(
            receptor,
            ligand,
            offsets,
            neighbors,
            config.receptor_count,
            q,
            i,
        )
    };
    if thread::threadIdx_x() == 0 {
        let row = boxed_row::<GRAD>(physical, config, unsafe { (*ligand.add(q)).position });
        unsafe {
            *outputs.add(q) = row;
        }
    }
}

#[inline(always)]
pub(super) fn boxed_row<const GRAD: bool>(
    physical: AtomResult,
    config: PoseConfig,
    position: [f32; 3],
) -> PoseRow {
    let mut row = PoseRow {
        physical,
        penalty: 0.0,
        box_gradient: [0.0; 3],
    };
    if config.stiffness > 0.0 {
        let mut axis = 0;
        while axis < 3 {
            let x = position[axis];
            let d = x - x.max(config.low[axis]).min(config.high[axis]);
            row.penalty += 0.5 * config.stiffness * d * d;
            if GRAD {
                row.box_gradient[axis] = config.stiffness * d;
            }
            axis += 1;
        }
    }
    row
}

#[derive(Clone, Copy)]
pub(crate) struct ScalarScorer {
    pub receptor: *const Site,
    pub ligand: *const Site,
    pub heavy: *const u32,
    pub offsets: *const u32,
    pub neighbors: *const Neighbor,
    pub config: PoseConfig,
}

impl ScalarScorer {
    #[inline(always)]
    unsafe fn posed_site(&self, i: usize, coords: *const super::abi::FdVec3F32) -> Site {
        let coord = unsafe { *coords.add(*self.heavy.add(i) as usize) };
        Site {
            position: [coord.x, coord.y, coord.z],
            ..unsafe { *self.ligand.add(i) }
        }
    }

    #[inline(always)]
    pub unsafe fn evaluate<const GRAD: bool>(
        &self,
        coords: *const super::abi::FdVec3F32,
        gradients: *mut super::abi::FdVec3F32,
        atoms: usize,
    ) -> Result<(f32, f32, f32), u32> {
        if GRAD {
            for i in 0..atoms {
                unsafe { *gradients.add(i) = Default::default() };
            }
        }
        let mut terms = [0.0; 5];
        let mut penalty = 0.0;
        for i in 0..self.config.atoms as usize {
            let a = unsafe { self.posed_site(i, coords) };
            let mut sum = AtomResult::default();
            for j in 0..self.config.receptor_count as usize {
                add_pair::<true, GRAD>(a, unsafe { *self.receptor.add(j) }, 1.0, true, &mut sum);
            }
            let start = unsafe { *self.offsets.add(i) };
            let end = unsafe { *self.offsets.add(i + 1) };
            for j in start..end {
                let edge = unsafe { *self.neighbors.add(j as usize) };
                let other = edge.atom as usize;
                add_pair::<false, GRAD>(
                    a,
                    unsafe { self.posed_site(other, coords) },
                    edge.scale,
                    i < other,
                    &mut sum,
                );
            }
            if sum.status != 0 {
                return Err(if sum.status & FD_PAIR_NONFINITE != 0 {
                    FD_PAIR_NONFINITE
                } else {
                    FD_PAIR_SINGULAR
                });
            }
            let row = boxed_row::<GRAD>(sum, self.config, a.position);
            penalty += row.penalty;
            for k in 0..5 {
                terms[k] += sum.terms[k];
            }
            if GRAD {
                let g = sum.gradient;
                let b = row.box_gradient;
                unsafe {
                    *gradients.add(*self.heavy.add(i) as usize) = super::abi::FdVec3F32 {
                        x: g[0] + b[0],
                        y: g[1] + b[1],
                        z: g[2] + b[2],
                        _pad: 0.0,
                    }
                };
            }
        }
        Ok((terms[0] + terms[1] + terms[2], terms[3] + terms[4], penalty))
    }
}

/// # Safety
/// Host checks the pose-major spans, CSR, configuration and output capacity.
/// All device buffers remain live through stream completion.
#[kernel]
pub unsafe fn fd_ferrum_s0_pose_values_f32(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    config: *const PoseConfig,
    outputs: *mut PoseRow,
    rows: u32,
) {
    unsafe { pose_row::<false>(receptor, ligand, offsets, neighbors, config, outputs, rows) }
}

/// # Safety
/// Host checks the pose-major spans, CSR, configuration and output capacity.
/// All device buffers remain live through stream completion.
#[kernel]
pub unsafe fn fd_ferrum_s0_pose_gradients_f32(
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    config: *const PoseConfig,
    outputs: *mut PoseRow,
    rows: u32,
) {
    unsafe { pose_row::<true>(receptor, ligand, offsets, neighbors, config, outputs, rows) }
}
