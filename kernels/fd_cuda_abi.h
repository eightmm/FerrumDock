#ifndef FD_CUDA_ABI_H
#define FD_CUDA_ABI_H

#include <stdint.h>
#include <stddef.h>

/* FP32, C layout, alignment 4. Coordinates and radii are angstroms.
 * Arrays are paired by index and retain input atom order. Energies are
 * kcal/mol; Cartesian derivatives of energy w.r.t. left are kcal/(mol*A).
 * All padding must be initialized to zero. */
typedef struct { float x, y, z, radius; uint32_t flags, _pad; } FdAtomSiteF32;
typedef struct { float gauss1, gauss2, repulsion, hydrophobic, hydrogen_bond, cutoff; } FdVinaWeightsF32;
typedef struct { float energy, grad_x, grad_y, grad_z; uint32_t status, _pad; } FdPairEvalOutF32;

#define FD_HYDROPHOBIC 1u
#define FD_DONOR 2u
#define FD_ACCEPTOR 4u
#define FD_PAIR_OK 0u
#define FD_PAIR_SINGULAR 1u

#if defined(__cplusplus)
static_assert(sizeof(FdAtomSiteF32) == 24 && alignof(FdAtomSiteF32) == 4, "atom ABI");
static_assert(sizeof(FdVinaWeightsF32) == 24 && alignof(FdVinaWeightsF32) == 4, "weights ABI");
static_assert(sizeof(FdPairEvalOutF32) == 24 && alignof(FdPairEvalOutF32) == 4, "output ABI");
static_assert(offsetof(FdAtomSiteF32, flags) == 16 && offsetof(FdPairEvalOutF32, status) == 16, "field ABI");
#endif
#endif
