//! Bounded cell-diverse selection for staged search.
use cuda_device::{kernel, shared::SharedArray, thread};

const THREADS: usize = 128;
const NONE: u32 = u32::MAX;

#[inline(always)]
fn precedes(energy: f32, index: u32, best_energy: f32, best_index: u32) -> bool {
    energy < best_energy || (energy == best_energy && index < best_index)
}

/// Greedily retain the minimum (energy, original index), then retire every
/// candidate in that cell. This yields the first distinct cells in sorted order.
///
/// # Safety
/// Launch exactly one block of 128 threads. Inputs contain `count` initialized
/// finite energies and cell IDs; `count <= 4096`, `0 < keep <= min(count, 256)`.
/// Output has `keep` writable u32 entries, disjoint from the inputs. Unfilled
/// entries are u32::MAX. All lanes participate in each block barrier.
#[kernel]
pub unsafe fn fd_shortlist_f32(
    energies: *const f32,
    cells: *const u32,
    output: *mut u32,
    count: u32,
    keep: u32,
) {
    static mut BEST: SharedArray<u32, THREADS> = SharedArray::UNINIT;
    let lane = thread::threadIdx_x() as usize;
    // Each lane owns at most 32 strided candidates. A bit remains set until
    // that candidate's cell has been selected. No cross-lane writes are needed.
    let mut active = u32::MAX;
    let mut slot = 0;
    while slot < keep {
        let mut best = NONE;
        let mut best_energy = f32::INFINITY;
        let mut index = lane;
        let mut bit = 0;
        while index < count as usize {
            if active & (1 << bit) != 0 {
                let energy = unsafe { *energies.add(index) };
                if precedes(energy, index as u32, best_energy, best) {
                    best = index as u32;
                    best_energy = energy;
                }
            }
            bit += 1;
            index += THREADS;
        }
        unsafe { BEST[lane] = best };
        thread::sync_threads();
        let mut stride = THREADS / 2;
        while stride > 0 {
            if lane < stride {
                let left = unsafe { BEST[lane] };
                let right = unsafe { BEST[lane + stride] };
                if right != NONE
                    && (left == NONE
                        || precedes(
                            unsafe { *energies.add(right as usize) },
                            right,
                            unsafe { *energies.add(left as usize) },
                            left,
                        ))
                {
                    unsafe { BEST[lane] = right };
                }
            }
            thread::sync_threads();
            stride /= 2;
        }
        let winner = unsafe { BEST[0] };
        if winner == NONE {
            if lane == 0 {
                while slot < keep {
                    unsafe { *output.add(slot as usize) = NONE };
                    slot += 1;
                }
            }
            return;
        }
        if lane == 0 {
            unsafe { *output.add(slot as usize) = winner };
        }
        let cell = unsafe { *cells.add(winner as usize) };
        let mut index = lane;
        let mut bit = 0;
        while index < count as usize {
            if unsafe { *cells.add(index) } == cell {
                active &= !(1 << bit);
            }
            bit += 1;
            index += THREADS;
        }
        // Finish consuming BEST[0] before any lane starts the next reduction.
        thread::sync_threads();
        slot += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::precedes;

    #[test]
    fn stable_numeric_order() {
        assert!(precedes(-3.0, 9, -2.0, 0));
        assert!(precedes(2.0, 1, 2.0, 2));
        assert!(precedes(0.0, 1, -0.0, 2));
        assert!(!precedes(-0.0, 2, 0.0, 1));
        assert!(!precedes(2.0, 2, 2.0, 2));
    }
}
