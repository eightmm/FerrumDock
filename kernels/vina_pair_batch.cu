#include "fd_cuda_abi.h"
#include <math.h>

/* weights points to one device-resident FdVinaWeightsF32. All arrays contain
 * count elements. No input or output ranges may overlap. Output status is
 * singular for coincident centers; in that case energy and gradient are zero. */
extern "C" __global__ void fd_vina_pair_batch_f32(
    const FdAtomSiteF32 *left, const FdAtomSiteF32 *right,
    const FdVinaWeightsF32 *weights, FdPairEvalOutF32 *out, uint32_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const FdAtomSiteF32 a = left[i], b = right[i];
    const FdVinaWeightsF32 w = *weights;
    FdPairEvalOutF32 result = {};
    const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    const float d2 = x*x + y*y + z*z;
    const float r = sqrtf(d2);
    if (!isfinite(d2) || !isfinite(r)) {
        result.status = FD_PAIR_NONFINITE;
    } else if (r == 0.0f) {
        result.status = FD_PAIR_SINGULAR;
    } else if (r < w.cutoff) {
        const float d = r - a.radius - b.radius;
        const float q = d - 3.0f;
        const float d_sq = d*d, q_sq = q*q;
        if (!isfinite(d) || !isfinite(q) || !isfinite(d_sq) || !isfinite(q_sq)) {
            result.status = FD_PAIR_NONFINITE;
            out[i] = result;
            return;
        }
        const float g1 = expf(-4.0f*d_sq), g2 = expf(-0.25f*q_sq);
        float energy = w.gauss1*g1 + w.gauss2*g2;
        float derivative = w.gauss1*(-8.0f*d*g1) + w.gauss2*(-0.5f*q*g2);
        if (d < 0.0f) {
            energy += w.repulsion*d*d;
            derivative += w.repulsion*2.0f*d;
        }
        if ((a.flags & b.flags & FD_HYDROPHOBIC) != 0) {
            if (d <= 0.5f) energy += w.hydrophobic;
            else if (d < 1.5f) {
                energy += w.hydrophobic*(1.5f-d);
                derivative -= w.hydrophobic;
            }
        }
        if (((a.flags & FD_DONOR) && (b.flags & FD_ACCEPTOR)) ||
            ((b.flags & FD_DONOR) && (a.flags & FD_ACCEPTOR))) {
            if (d <= -0.7f) energy += w.hydrogen_bond;
            else if (d < 0.0f) {
                energy += w.hydrogen_bond*(-d/0.7f);
                derivative -= w.hydrogen_bond/0.7f;
            }
        }
        result.energy = energy;
        result.grad_x = (x/r)*derivative;
        result.grad_y = (y/r)*derivative;
        result.grad_z = (z/r)*derivative;
        if (!isfinite(d) || !isfinite(q) || !isfinite(energy) || !isfinite(derivative) ||
            !isfinite(result.grad_x) || !isfinite(result.grad_y) || !isfinite(result.grad_z)) {
            result = {};
            result.status = FD_PAIR_NONFINITE;
        }
    }
    out[i] = result;
}
