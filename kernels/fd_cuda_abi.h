#ifndef FD_CUDA_ABI_H
#define FD_CUDA_ABI_H

#if defined(__CUDACC_RTC__)
/* NVRTC has no system headers; these match the LP64 host definitions. */
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#include <stddef.h>
#endif

/* FP32, C layout, alignment 4. Coordinates and radii are angstroms.
 * Arrays are paired by index and retain input atom order. Energies are
 * kcal/mol; Cartesian derivatives of energy w.r.t. left are kcal/(mol*A).
 * All padding must be initialized to zero; flags use only bits 0..2.
 * Pair left, right and output each contain count records; weights contains one.
 * All kernel pointers are device allocations owned by the caller, which keeps
 * them alive until the launch stream completes and synchronizes before reading.
 * Status: 0 ok, 1 singular, 2 nonfinite (the latter two have zero outputs).
 * Bundled PTX uses ex2.approx.f32; nvcc default compilation may contract FMA.
 * Neither path promises strict IEEE transcendental or bitwise agreement. */
typedef struct { float x, y, z, radius; uint32_t flags, _pad; } FdAtomSiteF32;
typedef struct { float gauss1, gauss2, repulsion, hydrophobic, hydrogen_bond, cutoff; } FdVinaWeightsF32;
typedef struct { float energy, grad_x, grad_y, grad_z; uint32_t status, _pad; } FdPairEvalOutF32;

/* Device inputs use type-major grid [type][z][y][x], 19 types, and
 * pose-major coordinates. Dimensions are >= 2 and spacing is positive.
 * The host validates values, sizes, distinct in-range pairs and non-overlap
 * of mutable arrays with all other ranges. Even zero pairs require a valid
 * dummy device pointer. Output gradients are energy derivatives in atom order;
 * their padding is zero. Grid length is num_types*nx*ny*nz; atoms has
 * num_atoms entries, pairs num_pairs (or one dummy), coords and gradients
 * num_poses*num_atoms, outputs num_poses, header and weights one each.
 * Singular pairs contribute zero and set status 1.
 * All pointers passed to the kernels are device pointers. Launch the warp
 * kernel with exactly 128 threads per block. Completion follows CUDA stream
 * semantics; the caller owns allocations and synchronization. */
typedef struct {
    float origin_x, origin_y, origin_z, spacing;
    uint32_t nx, ny, nz, num_types;
    float box_min_x, box_min_y, box_min_z, box_max_x, box_max_y, box_max_z, penalty_stiffness;
} FdGridHeaderF32;
typedef struct { uint32_t type_id; float radius; uint32_t flags, _pad; } FdLigandAtomTemplateF32;
typedef struct { uint32_t atom_a, atom_b; } FdIntraPairU32;
typedef struct { float x, y, z, _pad; } FdVec3F32;
typedef struct { float inter_energy, intra_energy, box_penalty, total_energy; uint32_t status; } FdPoseEnergyGradOutF32;

#define FD_HYDROPHOBIC 1u
#define FD_DONOR 2u
#define FD_ACCEPTOR 4u
#define FD_PAIR_OK 0u
#define FD_PAIR_SINGULAR 1u
#define FD_PAIR_NONFINITE 2u

/* Scoring profile IDs. Vinardo changes XS probe radii (C 2.0, N 1.7, O 1.6),
 * gauss1 width (0.8), drops gauss2, and uses hydrophobic ramp 0..2.5 and
 * H-bond ramp -0.6..0. Receptor and ligand radii passed in records must come
 * from the same profile table; kernels never infer radii from atom names. */
#define FD_PROFILE_VINA 0u
#define FD_PROFILE_VINARDO 1u

/* Receptor grid build (fd_vina_build_grid_f32): receptor_atoms has
 * num_receptor_atoms records (a valid dummy allocation when zero) whose radius
 * and flags follow profile_id; out_grid_values has num_types*nx*ny*nz floats in
 * [type][z][y][x] order. Node (i,j,k) is origin + (i,j,k)*spacing. Geometry,
 * pair energies and accumulation use FP64; values are rounded once to FP32.
 * Atoms with center distance >= weights.cutoff are skipped; a coincident atom
 * contributes its finite r = 0 energy. Launch with 128 threads per block,
 * gridDim.x = ceil(nx*ny*nz/128) and gridDim.y = num_types. */

/* Device local optimization records (vina_local_opt.cu). Ligand atoms use the
 * input atom order; type_id is an XS type 0..18 or FD_NO_XS_TYPE. */
#define FD_NO_XS_TYPE 0xFFFFFFFFu
typedef struct {
    float ref_x, ref_y, ref_z, radius;
    uint32_t type_id, flags, _pad0, _pad1;
} FdLocalOptAtomF32;
typedef struct { float w, x, y, z; } FdVec4F32;
typedef struct { uint32_t parent_atom, child_atom, moving_offset, moving_len; } FdTorsionJointU32;
/* Common fields serve every variant. lbfgs_history (1..7) is used by OPT-01/02;
 * cautious_eps, curvature_c2 and max_step by OPT-02; adadelta_* by OPT-03.
 * profile_id selects the intramolecular pair equations and must match the
 * grid. All fields are validated on the host before launch. */
typedef struct {
    float pivot_x, pivot_y, pivot_z, gradient_tolerance;
    float initial_step, min_step, armijo_c1, backtrack_factor;
    float max_chart_rotation_rad;
    uint32_t max_iterations, max_evaluations, max_line_search_steps;
    uint32_t lbfgs_history, profile_id;
    float cautious_eps, curvature_c2;
    float max_step, adadelta_rho, adadelta_eps, adadelta_max_step_norm;
} FdLocalOptConfigF32;
typedef struct {
    float inter_energy, intra_energy, box_penalty, total_energy;
    float gradient_norm, max_box_violation;
    uint32_t iterations, evaluations, line_search_steps, status;
} FdLocalOptSummaryF32;

#define FD_OPT_CONVERGED 0u
#define FD_OPT_MAX_ITERATIONS 1u
#define FD_OPT_MAX_EVALUATIONS 2u
#define FD_OPT_LINE_SEARCH_FAILED 3u
#define FD_OPT_NUMERICAL_FAILURE 4u
/* OPT-03 only: the final iterate met the gradient tolerance but the returned
 * lowest-energy state does not. */
#define FD_OPT_BEST_STATE_NOT_CONVERGED 5u
#define FD_LBFGS_MAX_HISTORY 7u
/* Per-pose float count of work_hessian (BFGS inverse Hessian, or the L-BFGS
 * s/y ring, rho and alpha arrays). The host allocates with the same rule. */
#define FD_LOCAL_OPT_AUX_STRIDE(dim) \
    (((uint64_t)(dim) * (dim) > 2ull * FD_LBFGS_MAX_HISTORY * ((uint64_t)(dim) + 1ull)) \
         ? (uint64_t)(dim) * (dim) \
         : 2ull * FD_LBFGS_MAX_HISTORY * ((uint64_t)(dim) + 1ull))

#if defined(__cplusplus)
/* NVRTC checks sizes and alignment; host C++ compilers also check offsets. */
static_assert(sizeof(FdAtomSiteF32) == 24 && alignof(FdAtomSiteF32) == 4, "atom ABI");
static_assert(sizeof(FdVinaWeightsF32) == 24 && alignof(FdVinaWeightsF32) == 4, "weights ABI");
static_assert(sizeof(FdPairEvalOutF32) == 24 && alignof(FdPairEvalOutF32) == 4, "output ABI");
static_assert(sizeof(FdGridHeaderF32) == 60 && alignof(FdGridHeaderF32) == 4, "grid header ABI");
static_assert(sizeof(FdLigandAtomTemplateF32) == 16 && alignof(FdLigandAtomTemplateF32) == 4, "template ABI");
static_assert(sizeof(FdIntraPairU32) == 8 && alignof(FdIntraPairU32) == 4, "pair ABI");
static_assert(sizeof(FdVec3F32) == 16 && alignof(FdVec3F32) == 4, "vector ABI");
static_assert(sizeof(FdPoseEnergyGradOutF32) == 20 && alignof(FdPoseEnergyGradOutF32) == 4, "pose output ABI");
static_assert(sizeof(FdLocalOptAtomF32) == 32 && alignof(FdLocalOptAtomF32) == 4, "opt atom ABI");
static_assert(sizeof(FdVec4F32) == 16 && alignof(FdVec4F32) == 4, "vec4 ABI");
static_assert(sizeof(FdTorsionJointU32) == 16 && alignof(FdTorsionJointU32) == 4, "joint ABI");
static_assert(sizeof(FdLocalOptConfigF32) == 80 && alignof(FdLocalOptConfigF32) == 4, "opt config ABI");
static_assert(sizeof(FdLocalOptSummaryF32) == 40 && alignof(FdLocalOptSummaryF32) == 4, "opt summary ABI");
#if !defined(__CUDACC_RTC__)
static_assert(offsetof(FdAtomSiteF32, flags) == 16 && offsetof(FdPairEvalOutF32, status) == 16, "field ABI");
static_assert(offsetof(FdGridHeaderF32, nx) == 16 && offsetof(FdGridHeaderF32, box_min_x) == 32 && offsetof(FdGridHeaderF32, penalty_stiffness) == 56, "grid header fields");
static_assert(offsetof(FdLigandAtomTemplateF32, flags) == 8, "template fields");
static_assert(offsetof(FdIntraPairU32, atom_b) == 4, "pair fields");
static_assert(offsetof(FdVec3F32, _pad) == 12, "vector fields");
static_assert(offsetof(FdPoseEnergyGradOutF32, status) == 16, "pose output fields");
static_assert(offsetof(FdLocalOptAtomF32, type_id) == 16 && offsetof(FdLocalOptAtomF32, _pad1) == 28, "opt atom fields");
static_assert(offsetof(FdVec4F32, z) == 12, "vec4 fields");
static_assert(offsetof(FdTorsionJointU32, moving_len) == 12, "joint fields");
static_assert(offsetof(FdLocalOptConfigF32, max_iterations) == 36 && offsetof(FdLocalOptConfigF32, max_line_search_steps) == 44, "opt config fields");
static_assert(offsetof(FdLocalOptConfigF32, lbfgs_history) == 48 && offsetof(FdLocalOptConfigF32, profile_id) == 52 && offsetof(FdLocalOptConfigF32, cautious_eps) == 56 && offsetof(FdLocalOptConfigF32, curvature_c2) == 60, "opt config variant fields");
static_assert(offsetof(FdLocalOptConfigF32, max_step) == 64 && offsetof(FdLocalOptConfigF32, adadelta_rho) == 68 && offsetof(FdLocalOptConfigF32, adadelta_eps) == 72 && offsetof(FdLocalOptConfigF32, adadelta_max_step_norm) == 76, "opt config adadelta fields");
static_assert(offsetof(FdLocalOptSummaryF32, iterations) == 24 && offsetof(FdLocalOptSummaryF32, status) == 36, "opt summary fields");
#endif
#endif
#endif
