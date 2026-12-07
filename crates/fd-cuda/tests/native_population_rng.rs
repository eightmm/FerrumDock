#![deny(unsafe_code)]

#[path = "../../../device/fd-cuda-kernels/src/population_rng.rs"]
mod population_rng;

use fd_optim::mc_search::{derive_stream_rng, RngPhase};
use population_rng::{
    PopulationRng, PHASE_ACCEPTANCE, PHASE_INITIALIZATION, PHASE_MOVE_SELECTION, PHASE_MOVE_VALUE,
};

#[test]
fn population_streams_match_cpu_bit_for_bit() {
    let phases = [
        (PHASE_INITIALIZATION, RngPhase::Initialization),
        (PHASE_MOVE_SELECTION, RngPhase::MoveSelection),
        (PHASE_MOVE_VALUE, RngPhase::MoveValue),
        (PHASE_ACCEPTANCE, RngPhase::Acceptance),
    ];
    let identities = [
        (0, 0, 0, 0, 0),
        (42, 0x0123_4567_89ab_cdef, 3, 100, 7),
        (u64::MAX, 0, u32::MAX as usize, 1, 0),
        (1 << 63, u64::MAX, usize::MAX, 0, 1),
        (0, 1 << 63, 0, usize::MAX, usize::MAX),
        (u64::MAX, u64::MAX, usize::MAX, usize::MAX, usize::MAX),
    ];

    for (phase, cpu_phase) in phases {
        for identity @ (seed, ligand, slot, proposal, retry) in identities {
            let mut device = PopulationRng::derive(
                seed,
                ligand,
                slot as u64,
                phase,
                proposal as u64,
                retry as u64,
            );
            let mut cpu = derive_stream_rng(seed, ligand, slot, cpu_phase, proposal, retry);
            for pair in 0..128 {
                assert_eq!(
                    device.next_u64(),
                    cpu.next_u64(),
                    "{cpu_phase:?} {identity:?}, integer draw in pair {pair}"
                );
                assert_eq!(
                    device.next_f64_unit().to_bits(),
                    cpu.next_f64_unit().to_bits(),
                    "{cpu_phase:?} {identity:?}, FP64 draw in pair {pair}"
                );
            }
        }
    }
}
