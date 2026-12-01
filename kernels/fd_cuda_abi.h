#ifndef FD_CUDA_ABI_H
#define FD_CUDA_ABI_H

#include <stdint.h>
#include <stddef.h>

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

#if defined(__cplusplus)
static_assert(sizeof(FdAtomSiteF32) == 24 && alignof(FdAtomSiteF32) == 4, "atom ABI");
static_assert(sizeof(FdVinaWeightsF32) == 24 && alignof(FdVinaWeightsF32) == 4, "weights ABI");
static_assert(sizeof(FdPairEvalOutF32) == 24 && alignof(FdPairEvalOutF32) == 4, "output ABI");
static_assert(offsetof(FdAtomSiteF32, flags) == 16 && offsetof(FdPairEvalOutF32, status) == 16, "field ABI");
static_assert(sizeof(FdGridHeaderF32) == 60 && alignof(FdGridHeaderF32) == 4, "grid header ABI");
static_assert(offsetof(FdGridHeaderF32, nx) == 16 && offsetof(FdGridHeaderF32, box_min_x) == 32 && offsetof(FdGridHeaderF32, penalty_stiffness) == 56, "grid header fields");
static_assert(sizeof(FdLigandAtomTemplateF32) == 16 && alignof(FdLigandAtomTemplateF32) == 4 && offsetof(FdLigandAtomTemplateF32, flags) == 8, "template ABI");
static_assert(sizeof(FdIntraPairU32) == 8 && alignof(FdIntraPairU32) == 4 && offsetof(FdIntraPairU32, atom_b) == 4, "pair ABI");
static_assert(sizeof(FdVec3F32) == 16 && alignof(FdVec3F32) == 4 && offsetof(FdVec3F32, _pad) == 12, "vector ABI");
static_assert(sizeof(FdPoseEnergyGradOutF32) == 20 && alignof(FdPoseEnergyGradOutF32) == 4 && offsetof(FdPoseEnergyGradOutF32, status) == 16, "pose output ABI");
#endif
#endif
