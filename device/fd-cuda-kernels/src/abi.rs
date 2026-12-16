//! C ABI records and constants matching `kernels/fd_cuda_abi.h`.

use core::mem::{align_of, offset_of, size_of};

pub const FD_HYDROPHOBIC: u32 = 1;
pub const FD_DONOR: u32 = 2;
pub const FD_ACCEPTOR: u32 = 4;

pub const FD_PAIR_OK: u32 = 0;
pub const FD_PAIR_SINGULAR: u32 = 1;
pub const FD_PAIR_NONFINITE: u32 = 2;

pub const FD_PROFILE_VINA: u32 = 0;
pub const FD_PROFILE_VINARDO: u32 = 1;

pub const FD_NO_XS_TYPE: u32 = 0xFFFF_FFFF;

pub const FD_OPT_CONVERGED: u32 = 0;
pub const FD_OPT_MAX_ITERATIONS: u32 = 1;
pub const FD_OPT_MAX_EVALUATIONS: u32 = 2;
pub const FD_OPT_LINE_SEARCH_FAILED: u32 = 3;
pub const FD_OPT_NUMERICAL_FAILURE: u32 = 4;
pub const FD_OPT_BEST_STATE_NOT_CONVERGED: u32 = 5;
pub const FD_LBFGS_MAX_HISTORY: u32 = 7;
pub const FD_GRID_BUILD_TILE: usize = 128;

pub const FD_MC_OPT_BFGS: u32 = 0;
pub const FD_MC_OPT_LBFGS: u32 = 1;

/// XS probe radii per profile (`[Vina, Vinardo]`), matching `kernels/vina_grid_eval.cu`.
pub const FD_XS_RADIUS: [[f64; 19]; 2] = [
    [
        1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3,
        1.2,
    ],
    [
        2.0, 2.0, 1.7, 1.7, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3,
        1.2,
    ],
];

/// Bit 0 hydrophobic, bit 1 donor, bit 2 acceptor (profile independent).
pub const FD_XS_FLAGS: [u32; 19] = [1, 0, 0, 2, 4, 6, 0, 2, 4, 6, 0, 0, 1, 1, 1, 1, 0, 0, 2];

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdAtomSiteF32 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub radius: f32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVinaWeightsF32 {
    pub gauss1: f32,
    pub gauss2: f32,
    pub repulsion: f32,
    pub hydrophobic: f32,
    pub hydrogen_bond: f32,
    pub cutoff: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdPairEvalOutF32 {
    pub energy: f32,
    pub grad_x: f32,
    pub grad_y: f32,
    pub grad_z: f32,
    pub status: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdGridHeaderF32 {
    pub origin_x: f32,
    pub origin_y: f32,
    pub origin_z: f32,
    pub spacing: f32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub num_types: u32,
    pub box_min_x: f32,
    pub box_min_y: f32,
    pub box_min_z: f32,
    pub box_max_x: f32,
    pub box_max_y: f32,
    pub box_max_z: f32,
    pub penalty_stiffness: f32,
}

impl FdGridHeaderF32 {
    // Only the resident sampling header packs this flag. The builder and
    // host always use the validated channel count without flags.
    const BOX_PROJECTION: u32 = 1 << 31;

    #[inline(always)]
    pub fn projects_to_box(self) -> bool {
        self.num_types & Self::BOX_PROJECTION != 0
    }

    #[inline(always)]
    pub fn channels(self) -> u32 {
        self.num_types & !Self::BOX_PROJECTION
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLigandAtomTemplateF32 {
    pub type_id: u32,
    pub radius: f32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FdIntraPairU32 {
    pub atom_a: u32,
    pub atom_b: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVec3F32 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdPoseEnergyGradOutF32 {
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub status: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptAtomF32 {
    pub ref_x: f32,
    pub ref_y: f32,
    pub ref_z: f32,
    pub radius: f32,
    pub type_id: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVec4F32 {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FdTorsionJointU32 {
    pub parent_atom: u32,
    pub child_atom: u32,
    pub moving_offset: u32,
    pub moving_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptConfigF32 {
    pub pivot_x: f32,
    pub pivot_y: f32,
    pub pivot_z: f32,
    pub gradient_tolerance: f32,
    pub initial_step: f32,
    pub min_step: f32,
    pub armijo_c1: f32,
    pub backtrack_factor: f32,
    pub max_chart_rotation_rad: f32,
    pub max_iterations: u32,
    pub max_evaluations: u32,
    pub max_line_search_steps: u32,
    pub lbfgs_history: u32,
    pub profile_id: u32,
    pub cautious_eps: f32,
    pub curvature_c2: f32,
    pub max_step: f32,
    pub adadelta_rho: f32,
    pub adadelta_eps: f32,
    pub adadelta_max_step_norm: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptSummaryF32 {
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub gradient_norm: f32,
    pub max_box_violation: f32,
    pub iterations: u32,
    pub evaluations: u32,
    pub line_search_steps: u32,
    pub status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FdStericSolveF32 {
    pub summary: FdLocalOptSummaryF32,
    pub translation: FdVec3F32,
    pub orientation: FdVec4F32,
    pub proposal: u32,
    pub kind: u32,
    pub eligible: u32,
    pub accepted: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FdStericSolveF32>() == 88);
    assert!(core::mem::align_of::<FdStericSolveF32>() == 4);
    assert!(core::mem::offset_of!(FdStericSolveF32, translation) == 40);
    assert!(core::mem::offset_of!(FdStericSolveF32, orientation) == 56);
    assert!(core::mem::offset_of!(FdStericSolveF32, proposal) == 72);
    assert!(core::mem::offset_of!(FdStericSolveF32, accepted) == 84);
};

/// Element offsets and counts for one pose in a packed OPT-00 launch.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FdRaggedLocalOptPoseU32 {
    pub atom_offset: u32,
    pub num_atoms: u32,
    pub joint_offset: u32,
    pub num_torsions: u32,
    pub pair_offset: u32,
    pub num_pairs: u32,
    pub torsion_offset: u32,
    pub coord_offset: u32,
    pub vec_offset: u32,
    pub aux_offset: u32,
    pub config_index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdMcConfigF32 {
    pub opt: FdLocalOptConfigF32,
    pub temperature_energy: f32,
    pub translation_step_angstrom: f32,
    pub rotation_step_rad: f32,
    pub torsion_step_rad: f32,
    pub prob_translation: f32,
    pub prob_rotation: f32,
    pub prob_torsion: f32,
    pub feasibility_tolerance: f32,
    pub optimizer_variant: u32,
    pub chunk_steps: u32,
    pub max_init_attempts: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdMcChainStateF32 {
    pub rng_state: u64,
    pub rng_inc: u64,
    pub cur_total_energy: f32,
    pub cur_inter_energy: f32,
    pub cur_intra_energy: f32,
    pub cur_box_penalty: f32,
    pub cur_max_box_violation: f32,
    pub cur_grad_norm: f32,
    pub best_total_energy: f32,
    pub best_inter_energy: f32,
    pub best_intra_energy: f32,
    pub best_box_penalty: f32,
    pub best_max_box_violation: f32,
    pub initialized: u32,
    pub has_best: u32,
    pub best_feasible: u32,
    pub best_step: u32,
    pub proposal_index: u32,
    pub proposals_attempted: u32,
    pub proposals_accepted_mc: u32,
    pub proposals_rejected_mc: u32,
    pub proposals_rejected_local: u32,
    pub proposals_truncated_local: u32,
    pub proposals_infeasible: u32,
    pub remaining_evals: u32,
    pub total_evaluations: u32,
    pub total_iterations: u32,
    pub budget_exhausted: u32,
}

// Compile-time ABI layout checks mirroring `kernels/fd_cuda_abi.h`.
const _: () = {
    assert!(size_of::<FdAtomSiteF32>() == 24 && align_of::<FdAtomSiteF32>() == 4);
    assert!(offset_of!(FdAtomSiteF32, flags) == 16 && offset_of!(FdAtomSiteF32, _pad) == 20);

    assert!(size_of::<FdVinaWeightsF32>() == 24 && align_of::<FdVinaWeightsF32>() == 4);
    assert!(offset_of!(FdVinaWeightsF32, cutoff) == 20);

    assert!(size_of::<FdPairEvalOutF32>() == 24 && align_of::<FdPairEvalOutF32>() == 4);
    assert!(offset_of!(FdPairEvalOutF32, status) == 16 && offset_of!(FdPairEvalOutF32, _pad) == 20);

    assert!(size_of::<FdGridHeaderF32>() == 60 && align_of::<FdGridHeaderF32>() == 4);
    assert!(
        offset_of!(FdGridHeaderF32, nx) == 16
            && offset_of!(FdGridHeaderF32, box_min_x) == 32
            && offset_of!(FdGridHeaderF32, penalty_stiffness) == 56
    );

    assert!(
        size_of::<FdLigandAtomTemplateF32>() == 16 && align_of::<FdLigandAtomTemplateF32>() == 4
    );
    assert!(offset_of!(FdLigandAtomTemplateF32, flags) == 8);

    assert!(size_of::<FdIntraPairU32>() == 8 && align_of::<FdIntraPairU32>() == 4);
    assert!(offset_of!(FdIntraPairU32, atom_b) == 4);

    assert!(size_of::<FdVec3F32>() == 16 && align_of::<FdVec3F32>() == 4);
    assert!(offset_of!(FdVec3F32, _pad) == 12);

    assert!(size_of::<FdPoseEnergyGradOutF32>() == 20 && align_of::<FdPoseEnergyGradOutF32>() == 4);
    assert!(offset_of!(FdPoseEnergyGradOutF32, status) == 16);

    assert!(size_of::<FdLocalOptAtomF32>() == 32 && align_of::<FdLocalOptAtomF32>() == 4);
    assert!(
        offset_of!(FdLocalOptAtomF32, type_id) == 16 && offset_of!(FdLocalOptAtomF32, _pad1) == 28
    );

    assert!(size_of::<FdVec4F32>() == 16 && align_of::<FdVec4F32>() == 4);
    assert!(offset_of!(FdVec4F32, z) == 12);

    assert!(size_of::<FdTorsionJointU32>() == 16 && align_of::<FdTorsionJointU32>() == 4);
    assert!(offset_of!(FdTorsionJointU32, moving_len) == 12);

    assert!(size_of::<FdLocalOptConfigF32>() == 80 && align_of::<FdLocalOptConfigF32>() == 4);
    assert!(
        offset_of!(FdLocalOptConfigF32, max_iterations) == 36
            && offset_of!(FdLocalOptConfigF32, max_line_search_steps) == 44
            && offset_of!(FdLocalOptConfigF32, lbfgs_history) == 48
            && offset_of!(FdLocalOptConfigF32, profile_id) == 52
            && offset_of!(FdLocalOptConfigF32, cautious_eps) == 56
            && offset_of!(FdLocalOptConfigF32, curvature_c2) == 60
            && offset_of!(FdLocalOptConfigF32, max_step) == 64
            && offset_of!(FdLocalOptConfigF32, adadelta_rho) == 68
            && offset_of!(FdLocalOptConfigF32, adadelta_eps) == 72
            && offset_of!(FdLocalOptConfigF32, adadelta_max_step_norm) == 76
    );

    assert!(size_of::<FdLocalOptSummaryF32>() == 40 && align_of::<FdLocalOptSummaryF32>() == 4);
    assert!(
        offset_of!(FdLocalOptSummaryF32, iterations) == 24
            && offset_of!(FdLocalOptSummaryF32, status) == 36
    );

    assert!(
        size_of::<FdRaggedLocalOptPoseU32>() == 44 && align_of::<FdRaggedLocalOptPoseU32>() == 4
    );
    assert!(offset_of!(FdRaggedLocalOptPoseU32, atom_offset) == 0);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, num_atoms) == 4);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, joint_offset) == 8);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, num_torsions) == 12);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, pair_offset) == 16);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, num_pairs) == 20);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, torsion_offset) == 24);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, coord_offset) == 28);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, vec_offset) == 32);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, aux_offset) == 36);
    assert!(offset_of!(FdRaggedLocalOptPoseU32, config_index) == 40);

    assert!(size_of::<FdMcConfigF32>() == 124 && align_of::<FdMcConfigF32>() == 4);
    assert!(
        offset_of!(FdMcConfigF32, temperature_energy) == 80
            && offset_of!(FdMcConfigF32, optimizer_variant) == 112
            && offset_of!(FdMcConfigF32, chunk_steps) == 116
            && offset_of!(FdMcConfigF32, max_init_attempts) == 120
    );

    assert!(size_of::<FdMcChainStateF32>() == 120 && align_of::<FdMcChainStateF32>() == 8);
    assert!(
        offset_of!(FdMcChainStateF32, rng_inc) == 8
            && offset_of!(FdMcChainStateF32, cur_total_energy) == 16
            && offset_of!(FdMcChainStateF32, best_total_energy) == 40
            && offset_of!(FdMcChainStateF32, initialized) == 60
            && offset_of!(FdMcChainStateF32, remaining_evals) == 104
            && offset_of!(FdMcChainStateF32, budget_exhausted) == 116
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_layouts_match_fd_cuda_abi_h() {
        assert_eq!(
            (size_of::<FdAtomSiteF32>(), align_of::<FdAtomSiteF32>()),
            (24, 4)
        );
        assert_eq!(
            (
                size_of::<FdVinaWeightsF32>(),
                align_of::<FdVinaWeightsF32>()
            ),
            (24, 4)
        );
        assert_eq!(
            (
                size_of::<FdPairEvalOutF32>(),
                align_of::<FdPairEvalOutF32>()
            ),
            (24, 4)
        );
        assert_eq!(offset_of!(FdAtomSiteF32, flags), 16);
        assert_eq!(offset_of!(FdAtomSiteF32, _pad), 20);
        assert_eq!(offset_of!(FdVinaWeightsF32, cutoff), 20);
        assert_eq!(offset_of!(FdPairEvalOutF32, status), 16);
        assert_eq!(offset_of!(FdPairEvalOutF32, _pad), 20);
    }
}

/// Bounds, penalty and array lengths for direct fixed-pose scoring. All
/// positions are in angstroms and stiffness is in kcal/mol/angstrom^2.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FdDirectConfig {
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub stiffness: f32,
    pub receptors: u32,
    pub atoms: u32,
    pub pairs: u32,
    pub profile: u32,
}
const _: () = {
    assert!(core::mem::size_of::<FdDirectConfig>() == 44);
    assert!(core::mem::offset_of!(FdDirectConfig, receptors) == 28);
};
