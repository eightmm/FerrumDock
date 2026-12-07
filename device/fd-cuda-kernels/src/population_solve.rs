use crate::abi::{
    FD_OPT_NUMERICAL_FAILURE, FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32,
    FdLocalOptConfigF32, FdLocalOptSummaryF32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
    FdVinaWeightsF32,
};
use crate::local_opt;
use cuda_device::{kernel, thread};

/// Run OPT-00 BFGS with one thread per device-admitted population row.
///
/// A cap of zero leaves the row's outputs and workspace untouched. A cap
/// above the shared config's limit writes a numerical-failure summary with
/// zero work and leaves the pose outputs and workspace untouched. Other rows
/// receive the solver's outputs and counters unchanged.
///
/// # Safety
/// Use the homogeneous FP32 Vina/Vinardo grid and OPT-00 buffer contract
/// of [`crate::fd_vina_local_opt_bfgs_thread_f32`]. Launch in 1D with
/// one thread per row. Validate counts, topology, and the shared grid,
/// weights, and config before launch. Check all buffer spans for
/// `num_poses` rows with the solver's existing strides per row:
/// `num_torsions` for torsions, `num_atoms` for coordinates and atom
/// gradients, `8 * dim` for vectors, and `max(dim * dim, 14 * (dim + 1))`
/// for Hessian scratch, where `dim = 6 + num_torsions`.
/// `evaluation_caps` is the last parameter, an aligned device array of
/// `num_poses` `u32` values. Order cap and pose production before launch.
/// Keep inputs immutable and mutable spans disjoint through completion.
/// Consumers must check admission and summary status before using the
/// pose outputs.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_population_solve_bfgs_thread_f32(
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
    evaluation_caps: *const u32,
) {
    let pose = thread::index_1d().get();
    if pose >= num_poses as usize {
        return;
    }

    let cap = unsafe { *evaluation_caps.add(pose) };
    if cap == 0 {
        return;
    }

    let mut row_config = unsafe { *config };
    if cap > row_config.max_evaluations {
        unsafe {
            out_summary.add(pose).write(FdLocalOptSummaryF32 {
                status: FD_OPT_NUMERICAL_FAILURE,
                ..FdLocalOptSummaryF32::default()
            });
        }
        return;
    }

    row_config.max_evaluations = cap;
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
            &row_config,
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
