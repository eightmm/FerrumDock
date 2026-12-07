use cuda_device::{float, kernel, thread};

/// Direct receptor-frame RMSD in the caller's shared heavy-atom order.
///
/// # Safety
/// Both pointers must cover `atoms * 3` initialized FP64 scalars, with
/// `atoms > 0` and every byte offset representable.
#[inline(always)]
pub(crate) unsafe fn direct_rmsd_f64(a: *const f64, b: *const f64, atoms: u32) -> f64 {
    let mut sum = 0.0;
    let mut atom = 0;
    while atom < atoms as usize {
        let i = atom * 3;
        let x = unsafe { *a.add(i) - *b.add(i) };
        let y = unsafe { *a.add(i + 1) - *b.add(i + 1) };
        let z = unsafe { *a.add(i + 2) - *b.add(i + 2) };
        let xy = float::add_rn_f64(float::mul_rn_f64(x, x), float::mul_rn_f64(y, y));
        sum = float::add_rn_f64(sum, float::add_rn_f64(xy, float::mul_rn_f64(z, z)));
        atom += 1;
    }
    float::sqrt_rn_f64(float::div_rn_f64(sum, atoms as f64))
}

/// Process a generation's diversity decisions in offer order. One block owns
/// the bank. Threads measure different incumbent poses concurrently, keeping
/// each atom sum in the same FP64 order as the host direct RMSD reference.
/// Mode 0 updates the CSA bank. Mode 1 keeps the first diverse archive poses
/// from an energy-ordered input. Every update is visible to the next offer.
///
/// # Safety
/// Launch one block. The checked host ABI supplies xyz[row_capacity*atoms*3],
/// rows[poses], ranks[poses], slots[capacity], distances[capacity],
/// decisions[poses-initial]. xyz has row_capacity rows. rows translates the
/// logical offer order to slots in the persistent coordinate allocation.
/// The checked shape has positive atoms and capacity.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_population_diversity_f64(
    xyz: *const f64,
    rows: *const u32,
    ranks: *const u32,
    slots: *mut u32,
    distances: *mut f64,
    decisions: *mut u32,
    poses: u32,
    row_capacity: u32,
    atoms: u32,
    capacity: u32,
    initial: u32,
    cutoff: f64,
    mode: u32,
) {
    let lane = thread::threadIdx_x() as usize;
    let threads = thread::blockDim_x() as usize;
    let cap = capacity as usize;
    let count = atoms as usize;
    let mut slot = lane;
    while slot < cap {
        unsafe {
            *slots.add(slot) = if slot < initial as usize {
                slot as u32
            } else {
                u32::MAX
            }
        };
        slot += threads;
    }
    thread::sync_threads();
    let mut offered = initial;
    while offered < poses {
        // All lanes observe the last committed bank update at the barrier.
        // Once enough diverse poses are retained, the reference skips the tail.
        if mode == 1 && unsafe { *slots.add(cap - 1) } != u32::MAX {
            let mut tail = offered as usize + lane;
            while tail < poses as usize {
                unsafe { *decisions.add(tail - initial as usize) = u32::MAX };
                tail += threads;
            }
            return;
        }
        let mut slot = lane;
        while slot < cap {
            let incumbent = unsafe { *slots.add(slot) };
            if incumbent != u32::MAX {
                let row_a = unsafe { *rows.add(offered as usize) };
                let row_b = unsafe { *rows.add(incumbent as usize) };
                if row_a >= row_capacity || row_b >= row_capacity {
                    unsafe { *distances.add(slot) = f64::NAN };
                    slot += threads;
                    continue;
                }
                let a = row_a as usize * count * 3;
                let b = row_b as usize * count * 3;
                let rmsd = unsafe { direct_rmsd_f64(xyz.add(a), xyz.add(b), atoms) };
                unsafe { *distances.add(slot) = rmsd };
            }
            slot += threads;
        }
        thread::sync_threads();
        if lane == 0 {
            let mut size = 0;
            let mut nearest = 0;
            let mut best_distance = f64::INFINITY;
            let mut worst = 0;
            let mut worst_rank = 0;
            let mut valid = true;
            while size < cap {
                let incumbent = unsafe { *slots.add(size) };
                if incumbent == u32::MAX {
                    break;
                }
                let distance = unsafe { *distances.add(size) };
                if !distance.is_finite() {
                    valid = false;
                    break;
                }
                if mode == 1 && distance < cutoff {
                    best_distance = distance;
                    break;
                }
                if distance < best_distance {
                    best_distance = distance;
                    nearest = size;
                }
                let rank = unsafe { *ranks.add(incumbent as usize) };
                // Iterator::max_by uses the last equal element.
                if rank >= worst_rank {
                    worst = size;
                    worst_rank = rank;
                }
                size += 1;
            }
            let mut choice = u32::MAX;
            if !valid {
                choice = u32::MAX - 1;
            } else if best_distance < cutoff {
                if mode == 0 {
                    let incumbent = unsafe { *slots.add(nearest) };
                    if unsafe { *ranks.add(offered as usize) < *ranks.add(incumbent as usize) } {
                        choice = nearest as u32;
                    }
                }
            } else if size < cap {
                choice = size as u32;
            } else if mode == 0 && unsafe { *ranks.add(offered as usize) } < worst_rank {
                choice = worst as u32;
            }
            if choice < capacity {
                unsafe { *slots.add(choice as usize) = offered };
            }
            unsafe { *decisions.add((offered - initial) as usize) = choice };
        }
        thread::sync_threads();
        offered += 1;
    }
}
