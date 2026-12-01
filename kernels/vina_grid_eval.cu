#include "fd_cuda_abi.h"
#include <math.h>

/* Cell selection retains the interior one-sided derivative at both endpoints. */
__device__ static void axis(float x, float origin, float h, uint32_t n,
                            uint32_t *i, float *t, float *scale) {
    const float top = (float)(n - 1);
    const float upper = fmaf(h, top, origin);
    *scale = (x < origin || x > upper) ? 0.0f : 1.0f / h;
    const float u = fmaxf((x - origin) / h, 0.0f);
    /* Avoid converting the upper endpoint to an out-of-range cell. */
    if (x >= upper || u >= top) {
        *i = n - 2;
        *t = 1.0f;
    } else {
        *i = (uint32_t)u;
        *t = u - (float)*i;
    }
}

__device__ static void atom_eval(const float *grid, const FdGridHeaderF32 &h,
                                 const FdLigandAtomTemplateF32 &a, const FdVec3F32 &p,
                                 float *energy, float *penalty, FdVec3F32 *g) {
    uint32_t ix, iy, iz;
    float x, y, z, sx, sy, sz;
    axis(p.x, h.origin_x, h.spacing, h.nx, &ix, &x, &sx);
    axis(p.y, h.origin_y, h.spacing, h.ny, &iy, &y, &sy);
    axis(p.z, h.origin_z, h.spacing, h.nz, &iz, &z, &sz);
    float e = 0, gx = 0, gy = 0, gz = 0;
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                const uint64_t offset =
                    (((uint64_t)a.type_id * h.nz + iz + dz) * h.ny + iy + dy) * h.nx + ix + dx;
                const float value = grid[offset];
                const float wx = dx ? x : 1.0f - x;
                const float wy = dy ? y : 1.0f - y;
                const float wz = dz ? z : 1.0f - z;
                e += value * wx * wy * wz;
                gx += value * (dx ? 1.0f : -1.0f) * wy * wz * sx;
                gy += value * wx * (dy ? 1.0f : -1.0f) * wz * sy;
                gz += value * wx * wy * (dz ? 1.0f : -1.0f) * sz;
            }
        }
    }
    const float bx = p.x - fminf(fmaxf(p.x, h.box_min_x), h.box_max_x);
    const float by = p.y - fminf(fmaxf(p.y, h.box_min_y), h.box_max_y);
    const float bz = p.z - fminf(fmaxf(p.z, h.box_min_z), h.box_max_z);
    *energy = e;
    *penalty = 0.0f;
    *g = {gx, gy, gz, 0.0f};
    const float k = h.penalty_stiffness;
    if (k > 0.0f) {
        const float px = k * bx, py = k * by, pz = k * bz;
        *penalty = 0.5f * (px * bx + py * by + pz * bz);
        *g = {gx + px, gy + py, gz + pz, 0.0f};
    }
}

/* Kept in lockstep with vina_pair_batch.cu, including branch boundaries. */
__device__ static FdPairEvalOutF32 pair_eval(const FdLigandAtomTemplateF32 &a,
    const FdLigandAtomTemplateF32 &b, const FdVec3F32 &pa, const FdVec3F32 &pb,
    const FdVinaWeightsF32 &w) {
    FdPairEvalOutF32 result = {};
    const float x = pa.x-pb.x, y = pa.y-pb.y, z = pa.z-pb.z;
    const float r = sqrtf(x*x+y*y+z*z);
    if (r == 0.0f) {
        result.status = FD_PAIR_SINGULAR;
    } else if (r < w.cutoff) {
        const float d = r-a.radius-b.radius, q = d-3.0f;
        const float g1 = expf(-4.0f*d*d), g2 = expf(-0.25f*q*q);
        float e = w.gauss1*g1+w.gauss2*g2;
        float deriv = w.gauss1*(-8.0f*d*g1)+w.gauss2*(-0.5f*q*g2);
        if (d < 0.0f) {
            e += w.repulsion*d*d;
            deriv += w.repulsion*2.0f*d;
        }
        if ((a.flags & b.flags & FD_HYDROPHOBIC) != 0) {
            if (d <= 0.5f) {
                e += w.hydrophobic;
            } else if (d < 1.5f) {
                e += w.hydrophobic*(1.5f-d);
                deriv -= w.hydrophobic;
            }
        }
        if (((a.flags & FD_DONOR) && (b.flags & FD_ACCEPTOR)) ||
            ((b.flags & FD_DONOR) && (a.flags & FD_ACCEPTOR))) {
            if (d <= -0.7f) {
                e += w.hydrogen_bond;
            } else if (d < 0.0f) {
                e += w.hydrogen_bond*(-d/0.7f);
                deriv -= w.hydrogen_bond/0.7f;
            }
        }
        result.energy = e;
        result.grad_x = x/r*deriv;
        result.grad_y = y/r*deriv;
        result.grad_z = z/r*deriv;
    }
    return result;
}

extern "C" __global__ void fd_vina_grid_pose_thread_f32(
    const float *grid, const FdGridHeaderF32 *header,
    const FdLigandAtomTemplateF32 *atoms, const FdIntraPairU32 *pairs,
    const FdVinaWeightsF32 *weights, const FdVec3F32 *pose_coords,
    FdPoseEnergyGradOutF32 *out, FdVec3F32 *out_atom_grads,
    uint32_t num_atoms, uint32_t num_pairs, uint32_t num_poses) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose >= num_poses) return;
    const uint64_t base = pose * num_atoms;
    float inter = 0, intra = 0, penalty = 0;
    uint32_t status = FD_PAIR_OK;
    for (uint64_t i = 0; i < num_atoms; ++i) {
        float e, p;
        FdVec3F32 g;
        atom_eval(grid, *header, atoms[i], pose_coords[base+i], &e, &p, &g);
        inter += e;
        penalty += p;
        out_atom_grads[base + i] = g;
    }
    for (uint64_t i = 0; i < num_pairs; ++i) {
        const FdIntraPairU32 pair = pairs[i];
        const uint64_t left = base + pair.atom_a, right = base + pair.atom_b;
        const FdPairEvalOutF32 v = pair_eval(atoms[pair.atom_a], atoms[pair.atom_b],
                                             pose_coords[left], pose_coords[right], *weights);
        intra += v.energy;
        status |= v.status;
        FdVec3F32 *a = &out_atom_grads[left], *b = &out_atom_grads[right];
        a->x += v.grad_x;
        a->y += v.grad_y;
        a->z += v.grad_z;
        b->x -= v.grad_x;
        b->y -= v.grad_y;
        b->z -= v.grad_z;
    }
    out[pose] = {inter, intra, penalty, inter+intra+penalty, status};
}

extern "C" __global__ void fd_vina_grid_pose_warp_f32(
    const float *grid, const FdGridHeaderF32 *header,
    const FdLigandAtomTemplateF32 *atoms, const FdIntraPairU32 *pairs,
    const FdVinaWeightsF32 *weights, const FdVec3F32 *pose_coords,
    FdPoseEnergyGradOutF32 *out, FdVec3F32 *out_atom_grads,
    uint32_t num_atoms, uint32_t num_pairs, uint32_t num_poses) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t pose = (uint64_t)blockIdx.x * 4u + threadIdx.x / 32u;
    if (pose >= num_poses) return;
    const uint64_t base = pose * num_atoms;
    float inter = 0, intra = 0, penalty = 0;
    uint32_t status = FD_PAIR_OK;
    for (uint64_t i = lane; i < num_atoms; i += 32u) {
        float e, p;
        FdVec3F32 g;
        atom_eval(grid, *header, atoms[i], pose_coords[base+i], &e, &p, &g);
        inter += e;
        penalty += p;
        out_atom_grads[base + i] = g;
    }
    // Finish initializing every atom gradient before any pair adds to it.
    __syncwarp();
    for (uint64_t i = lane; i < num_pairs; i += 32u) {
        const FdIntraPairU32 pair = pairs[i];
        const uint64_t left = base + pair.atom_a, right = base + pair.atom_b;
        const FdPairEvalOutF32 v = pair_eval(atoms[pair.atom_a], atoms[pair.atom_b],
                                             pose_coords[left], pose_coords[right], *weights);
        intra += v.energy;
        status |= v.status;
        FdVec3F32 *a = &out_atom_grads[left], *b = &out_atom_grads[right];
        atomicAdd(&a->x, v.grad_x);
        atomicAdd(&a->y, v.grad_y);
        atomicAdd(&a->z, v.grad_z);
        atomicAdd(&b->x, -v.grad_x);
        atomicAdd(&b->y, -v.grad_y);
        atomicAdd(&b->z, -v.grad_z);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        inter += __shfl_xor_sync(0xffffffffu, inter, offset);
        intra += __shfl_xor_sync(0xffffffffu, intra, offset);
        penalty += __shfl_xor_sync(0xffffffffu, penalty, offset);
        status |= __shfl_xor_sync(0xffffffffu, status, offset);
    }
    if (lane == 0) out[pose] = {inter, intra, penalty, inter+intra+penalty, status};
}
