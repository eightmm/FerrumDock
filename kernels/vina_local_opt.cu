#if defined(__CUDACC_RTC__)
#define static_assert(cond, msg)
#endif
#include "fd_cuda_abi.h"
#if defined(__CUDACC_RTC__)
#undef static_assert
#endif
#include <math.h>

#define FD_NO_XS_TYPE 0xFFFFFFFFu

#define FD_OPT_CONVERGED 0u
#define FD_OPT_MAX_ITERATIONS 1u
#define FD_OPT_MAX_EVALUATIONS 2u
#define FD_OPT_LINE_SEARCH_FAILED 3u
#define FD_OPT_NUMERICAL_FAILURE 4u

typedef struct {
    float ref_x, ref_y, ref_z, radius;
    uint32_t type_id, flags, _pad0, _pad1;
} FdLocalOptAtomF32;

typedef struct {
    float w, x, y, z;
} FdVec4F32;

typedef struct {
    uint32_t parent_atom, child_atom, moving_offset, moving_len;
} FdTorsionJointU32;

typedef struct {
    float pivot_x, pivot_y, pivot_z, gradient_tolerance;
    float initial_step, min_step, armijo_c1, backtrack_factor;
    float max_chart_rotation_rad;
    uint32_t max_iterations, max_evaluations, max_line_search_steps;
} FdLocalOptConfigF32;

typedef struct {
    float inter_energy, intra_energy, box_penalty, total_energy;
    float gradient_norm, max_box_violation;
    uint32_t iterations, evaluations, line_search_steps, status;
} FdLocalOptSummaryF32;

#if defined(__cplusplus)
static_assert(sizeof(FdLocalOptAtomF32) == 32 && alignof(FdLocalOptAtomF32) == 4, "opt atom ABI");
static_assert(sizeof(FdVec4F32) == 16 && alignof(FdVec4F32) == 4, "vec4 ABI");
static_assert(sizeof(FdTorsionJointU32) == 16 && alignof(FdTorsionJointU32) == 4, "joint ABI");
static_assert(sizeof(FdLocalOptConfigF32) == 48 && alignof(FdLocalOptConfigF32) == 4, "opt config ABI");
static_assert(sizeof(FdLocalOptSummaryF32) == 40 && alignof(FdLocalOptSummaryF32) == 4, "opt summary ABI");
#if !defined(__CUDACC_RTC__)
static_assert(offsetof(FdLocalOptAtomF32, type_id) == 16 && offsetof(FdLocalOptAtomF32, _pad1) == 28, "opt atom fields");
static_assert(offsetof(FdVec4F32, z) == 12, "vec4 fields");
static_assert(offsetof(FdTorsionJointU32, moving_len) == 12, "joint fields");
static_assert(offsetof(FdLocalOptConfigF32, max_iterations) == 36 && offsetof(FdLocalOptConfigF32, max_line_search_steps) == 44, "opt config fields");
static_assert(offsetof(FdLocalOptSummaryF32, iterations) == 24 && offsetof(FdLocalOptSummaryF32, status) == 36, "opt summary fields");
#endif
#endif

__device__ static void axis(float x, float origin, float h, uint32_t n,
                            uint32_t *i, float *t, float *scale) {
    const float top = (float)(n - 1);
    const float upper = fmaf(h, top, origin);
    *scale = (x < origin || x > upper) ? 0.0f : 1.0f / h;
    const float u = fmaxf((x - origin) / h, 0.0f);
    if (x >= upper || u >= top) {
        *i = n - 2;
        *t = 1.0f;
    } else {
        *i = (uint32_t)u;
        *t = u - (float)*i;
    }
}

__device__ static void atom_eval(const float *grid, const FdGridHeaderF32 &h,
                                 const FdLocalOptAtomF32 &a, const FdVec3F32 &p,
                                 float *energy, float *penalty, float *max_viol, FdVec3F32 *g) {
    uint32_t ix, iy, iz;
    float x, y, z, sx, sy, sz;
    axis(p.x, h.origin_x, h.spacing, h.nx, &ix, &x, &sx);
    axis(p.y, h.origin_y, h.spacing, h.ny, &iy, &y, &sy);
    axis(p.z, h.origin_z, h.spacing, h.nz, &iz, &z, &sz);
    float e = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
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
    *max_viol = fmaxf(fabsf(bx), fmaxf(fabsf(by), fabsf(bz)));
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

__device__ static FdPairEvalOutF32 pair_eval(const FdLocalOptAtomF32 &a,
                                             const FdLocalOptAtomF32 &b,
                                             const FdVec3F32 &pa,
                                             const FdVec3F32 &pb,
                                             const FdVinaWeightsF32 &w) {
    FdPairEvalOutF32 result = {};
    const float x = pa.x - pb.x, y = pa.y - pb.y, z = pa.z - pb.z;
    const float r2 = x * x + y * y + z * z;
    if (!isfinite(r2)) {
        result.status = FD_PAIR_NONFINITE;
        return result;
    }
    const float r = sqrtf(r2);
    if (r == 0.0f) {
        result.status = FD_PAIR_SINGULAR;
        return result;
    }
    if (r < w.cutoff) {
        const float d = r - a.radius - b.radius;
        const float q = d - 3.0f;
        const float d2 = d * d;
        const float q2 = q * q;
        if (!isfinite(d) || !isfinite(q) || !isfinite(d2) || !isfinite(q2)) {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        const float g1 = expf(-4.0f * d2), g2 = expf(-0.25f * q2);
        float e = w.gauss1 * g1 + w.gauss2 * g2;
        float deriv = w.gauss1 * (-8.0f * d * g1) + w.gauss2 * (-0.5f * q * g2);
        if (d < 0.0f) {
            e += w.repulsion * d2;
            deriv += w.repulsion * 2.0f * d;
        }
        if ((a.flags & b.flags & FD_HYDROPHOBIC) != 0u) {
            if (d <= 0.5f) {
                e += w.hydrophobic;
            } else if (d < 1.5f) {
                e += w.hydrophobic * (1.5f - d);
                deriv -= w.hydrophobic;
            }
        }
        if (((a.flags & FD_DONOR) && (b.flags & FD_ACCEPTOR)) ||
            ((b.flags & FD_DONOR) && (a.flags & FD_ACCEPTOR))) {
            if (d <= -0.7f) {
                e += w.hydrogen_bond;
            } else if (d < 0.0f) {
                e += w.hydrogen_bond * (-d / 0.7f);
                deriv -= w.hydrogen_bond / 0.7f;
            }
        }
        result.energy = e;
        result.grad_x = (x / r) * deriv;
        result.grad_y = (y / r) * deriv;
        result.grad_z = (z / r) * deriv;
    }
    return result;
}

__device__ static bool quat_normalize(FdVec4F32 *q) {
    if (!isfinite(q->w) || !isfinite(q->x) || !isfinite(q->y) || !isfinite(q->z)) {
        return false;
    }
    const float scale = fmaxf(fmaxf(fabsf(q->w), fabsf(q->x)), fmaxf(fabsf(q->y), fabsf(q->z)));
    if (scale == 0.0f) {
        return false;
    }
    float w = q->w / scale;
    float x = q->x / scale;
    float y = q->y / scale;
    float z = q->z / scale;
    const float n = sqrtf(w * w + x * x + y * y + z * z);
    if (!isfinite(n) || n == 0.0f) {
        return false;
    }
    w /= n;
    x /= n;
    y /= n;
    z /= n;
    float sign = 1.0f;
    if (w != 0.0f) {
        sign = (w < 0.0f) ? -1.0f : 1.0f;
    } else if (x != 0.0f) {
        sign = (x < 0.0f) ? -1.0f : 1.0f;
    } else if (y != 0.0f) {
        sign = (y < 0.0f) ? -1.0f : 1.0f;
    } else if (z != 0.0f) {
        sign = (z < 0.0f) ? -1.0f : 1.0f;
    }
    q->w = w * sign + 0.0f;
    q->x = x * sign + 0.0f;
    q->y = y * sign + 0.0f;
    q->z = z * sign + 0.0f;
    return true;
}

__device__ static FdVec4F32 quat_mul(const FdVec4F32 &a, const FdVec4F32 &b) {
    FdVec4F32 r;
    r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return r;
}

__device__ static bool quat_exp(float px, float py, float pz, FdVec4F32 *out) {
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
        return false;
    }
    const float r = sqrtf(px * px + py * py + pz * pz);
    if (!isfinite(r)) {
        return false;
    }
    float w, s;
    if (r < 0.05f) {
        const float p2 = r * r;
        w = 1.0f - p2 * (1.0f / 8.0f) + (p2 * p2) * (1.0f / 384.0f);
        s = 0.5f - p2 * (1.0f / 48.0f) + (p2 * p2) * (1.0f / 3840.0f);
    } else {
        float sin_h, cos_h;
        sincosf(0.5f * r, &sin_h, &cos_h);
        w = cos_h;
        s = sin_h / r;
    }
    *out = {w, px * s, py * s, pz * s};
    return quat_normalize(out);
}

__device__ static void rotate_vec(const FdVec4F32 &q, float vx, float vy, float vz,
                                  float *ox, float *oy, float *oz) {
    const float tx = 2.0f * (q.y * vz - q.z * vy);
    const float ty = 2.0f * (q.z * vx - q.x * vz);
    const float tz = 2.0f * (q.x * vy - q.y * vx);
    *ox = vx + q.w * tx + (q.y * tz - q.z * ty);
    *oy = vy + q.w * ty + (q.z * tx - q.x * tz);
    *oz = vz + q.w * tz + (q.x * ty - q.y * tx);
}

__device__ static void j_left_transpose_mul(float px, float py, float pz,
                                            float gx, float gy, float gz,
                                            float *ox, float *oy, float *oz) {
    const float r = sqrtf(px * px + py * py + pz * pz);
    float c1, c2;
    if (r < 0.05f) {
        const float r2 = r * r;
        c1 = 0.5f - r2 * (1.0f / 24.0f) + (r2 * r2) * (1.0f / 720.0f);
        c2 = (1.0f / 6.0f) - r2 * (1.0f / 120.0f) + (r2 * r2) * (1.0f / 5040.0f);
    } else {
        float sin_r, cos_r;
        sincosf(r, &sin_r, &cos_r);
        const float r2 = r * r;
        c1 = (1.0f - cos_r) / r2;
        c2 = (r - sin_r) / (r2 * r);
    }
    const float kx = py * gz - pz * gy;
    const float ky = pz * gx - px * gz;
    const float kz = px * gy - py * gx;
    const float k2x = py * kz - pz * ky;
    const float k2y = pz * kx - px * kz;
    const float k2z = px * ky - py * kx;
    *ox = gx - c1 * kx + c2 * k2x;
    *oy = gy - c1 * ky + c2 * k2y;
    *oz = gz - c1 * kz + c2 * k2z;
}

__device__ static float wrap_angle_pi_f32(float angle) {
    const float pi = 3.14159265358979323846f;
    const float tau = 6.28318530717958647692f;
    float a = fmodf(angle, tau);
    if (a <= -pi) {
        a += tau;
    } else if (a > pi) {
        a -= tau;
    }
    return a + 0.0f;
}

__device__ static float vec_norm(const float *v, uint32_t dim) {
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        const float a = fabsf(v[i]);
        if (!isfinite(a)) {
            return a;
        }
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs == 0.0f) {
        return 0.0f;
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        const float s = v[i] / max_abs;
        sum += s * s;
    }
    return max_abs * sqrtf(sum);
}

__device__ static float vec_dot(const float *a, const float *b, uint32_t dim) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ static void reset_identity(float *h, uint32_t dim) {
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            h[i * dim + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
}

__device__ static bool eval_chart_pose(
    const float *grid,
    const FdGridHeaderF32 &header,
    const FdLocalOptAtomF32 *atoms,
    const FdTorsionJointU32 *joints,
    const uint32_t *moving_atoms,
    const FdIntraPairU32 *pairs,
    const FdVinaWeightsF32 &weights,
    const FdLocalOptConfigF32 &cfg,
    const FdVec3F32 &t0,
    const FdVec4F32 &q0,
    const float *theta0,
    const float *z,
    uint32_t num_atoms,
    uint32_t num_torsions,
    uint32_t num_pairs,
    FdVec3F32 *coords,
    FdVec3F32 *atom_grads,
    float *grad_z,
    float *out_inter,
    float *out_intra,
    float *out_box,
    float *out_total,
    float *out_max_viol) {
    // 1. Start from reference coordinates.
    for (uint32_t i = 0; i < num_atoms; ++i) {
        coords[i] = {atoms[i].ref_x, atoms[i].ref_y, atoms[i].ref_z, 0.0f};
    }

    // 2. Apply torsions in parent-before-child order.
    for (uint32_t j = 0; j < num_torsions; ++j) {
        const FdTorsionJointU32 jt = joints[j];
        const float angle = theta0[j] + z[6u + j];
        if (!isfinite(angle)) {
            return false;
        }
        if (angle != 0.0f) {
            const FdVec3F32 p = coords[jt.parent_atom];
            const FdVec3F32 c = coords[jt.child_atom];
            const float ax = c.x - p.x;
            const float ay = c.y - p.y;
            const float az = c.z - p.z;
            const float len = sqrtf(ax * ax + ay * ay + az * az);
            if (!isfinite(len) || len <= 1e-6f) {
                return false;
            }
            const float inv = 1.0f / len;
            const float ux = ax * inv, uy = ay * inv, uz = az * inv;
            float s, cc;
            sincosf(angle, &s, &cc);
            const float omc = 1.0f - cc;
            for (uint32_t m = 0; m < jt.moving_len; ++m) {
                const uint32_t a = moving_atoms[jt.moving_offset + m];
                const float vx = coords[a].x - c.x;
                const float vy = coords[a].y - c.y;
                const float vz = coords[a].z - c.z;
                const float udotv = ux * vx + uy * vy + uz * vz;
                const float cx = uy * vz - uz * vy;
                const float cy = uz * vx - ux * vz;
                const float cz = ux * vy - uy * vx;
                coords[a].x = c.x + vx * cc + cx * s + ux * (udotv * omc);
                coords[a].y = c.y + vy * cc + cy * s + uy * (udotv * omc);
                coords[a].z = c.z + vz * cc + cz * s + uz * (udotv * omc);
            }
        }
    }

    // 3. Global rigid transformation in fixed local chart: Q = Exp(phi) * Q0, t = t0 + delta_t.
    FdVec4F32 q_delta;
    if (!quat_exp(z[3], z[4], z[5], &q_delta)) {
        return false;
    }
    FdVec4F32 q = quat_mul(q_delta, q0);
    if (!quat_normalize(&q)) {
        return false;
    }
    const float tx = t0.x + z[0];
    const float ty = t0.y + z[1];
    const float tz = t0.z + z[2];
    const float piv_wx = cfg.pivot_x + tx;
    const float piv_wy = cfg.pivot_y + ty;
    const float piv_wz = cfg.pivot_z + tz;
    if (!isfinite(piv_wx) || !isfinite(piv_wy) || !isfinite(piv_wz)) {
        return false;
    }
    for (uint32_t i = 0; i < num_atoms; ++i) {
        const float dx = coords[i].x - cfg.pivot_x;
        const float dy = coords[i].y - cfg.pivot_y;
        const float dz = coords[i].z - cfg.pivot_z;
        float rx, ry, rz;
        rotate_vec(q, dx, dy, dz, &rx, &ry, &rz);
        const float wx = rx + piv_wx;
        const float wy = ry + piv_wy;
        const float wz = rz + piv_wz;
        if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz)) {
            return false;
        }
        coords[i] = {wx, wy, wz, 0.0f};
    }

    // 4. Grid lookup, box penalty, and intramolecular pairs.
    float inter = 0.0f, intra = 0.0f, box_pen = 0.0f, max_viol = 0.0f;
    for (uint32_t i = 0; i < num_atoms; ++i) {
        if (atoms[i].type_id == FD_NO_XS_TYPE) {
            atom_grads[i] = {0.0f, 0.0f, 0.0f, 0.0f};
        } else {
            float e = 0.0f, p = 0.0f, viol = 0.0f;
            FdVec3F32 g = {};
            atom_eval(grid, header, atoms[i], coords[i], &e, &p, &viol, &g);
            if (!isfinite(e) || !isfinite(p) || !isfinite(viol) ||
                !isfinite(g.x) || !isfinite(g.y) || !isfinite(g.z)) {
                return false;
            }
            inter += e;
            box_pen += p;
            if (viol > max_viol) {
                max_viol = viol;
            }
            atom_grads[i] = g;
        }
    }
    for (uint32_t k = 0; k < num_pairs; ++k) {
        const FdIntraPairU32 pair = pairs[k];
        const FdPairEvalOutF32 v = pair_eval(atoms[pair.atom_a], atoms[pair.atom_b],
                                             coords[pair.atom_a], coords[pair.atom_b], weights);
        if (v.status != FD_PAIR_OK ||
            !isfinite(v.energy) || !isfinite(v.grad_x) ||
            !isfinite(v.grad_y) || !isfinite(v.grad_z)) {
            return false;
        }
        intra += v.energy;
        atom_grads[pair.atom_a].x += v.grad_x;
        atom_grads[pair.atom_a].y += v.grad_y;
        atom_grads[pair.atom_a].z += v.grad_z;
        atom_grads[pair.atom_b].x -= v.grad_x;
        atom_grads[pair.atom_b].y -= v.grad_y;
        atom_grads[pair.atom_b].z -= v.grad_z;
    }
    const float total = inter + intra + box_pen;
    if (!isfinite(inter) || !isfinite(intra) || !isfinite(box_pen) || !isfinite(total)) {
        return false;
    }

    // 5. Project Cartesian gradients into fixed local chart z = (delta_t, phi, eta).
    float gtx = 0.0f, gty = 0.0f, gtz = 0.0f;
    float gwx = 0.0f, gwy = 0.0f, gwz = 0.0f;
    for (uint32_t i = 0; i < num_atoms; ++i) {
        const FdVec3F32 g = atom_grads[i];
        if (!isfinite(g.x) || !isfinite(g.y) || !isfinite(g.z)) {
            return false;
        }
        gtx += g.x;
        gty += g.y;
        gtz += g.z;
        const float rx = coords[i].x - piv_wx;
        const float ry = coords[i].y - piv_wy;
        const float rz = coords[i].z - piv_wz;
        gwx += ry * g.z - rz * g.y;
        gwy += rz * g.x - rx * g.z;
        gwz += rx * g.y - ry * g.x;
    }
    grad_z[0] = gtx;
    grad_z[1] = gty;
    grad_z[2] = gtz;
    float gpx, gpy, gpz;
    j_left_transpose_mul(z[3], z[4], z[5], gwx, gwy, gwz, &gpx, &gpy, &gpz);
    grad_z[3] = gpx;
    grad_z[4] = gpy;
    grad_z[5] = gpz;

    for (uint32_t j = 0; j < num_torsions; ++j) {
        const FdTorsionJointU32 jt = joints[j];
        const FdVec3F32 p = coords[jt.parent_atom];
        const FdVec3F32 c = coords[jt.child_atom];
        const float ax = c.x - p.x;
        const float ay = c.y - p.y;
        const float az = c.z - p.z;
        const float len = sqrtf(ax * ax + ay * ay + az * az);
        if (!isfinite(len) || len <= 1e-6f) {
            return false;
        }
        const float inv = 1.0f / len;
        const float ux = ax * inv, uy = ay * inv, uz = az * inv;
        float tqx = 0.0f, tqy = 0.0f, tqz = 0.0f;
        for (uint32_t m = 0; m < jt.moving_len; ++m) {
            const uint32_t a = moving_atoms[jt.moving_offset + m];
            const float rx = coords[a].x - c.x;
            const float ry = coords[a].y - c.y;
            const float rz = coords[a].z - c.z;
            const FdVec3F32 g = atom_grads[a];
            tqx += ry * g.z - rz * g.y;
            tqy += rz * g.x - rx * g.z;
            tqz += rx * g.y - ry * g.x;
        }
        grad_z[6u + j] = ux * tqx + uy * tqy + uz * tqz;
    }

    const uint32_t dim = 6u + num_torsions;
    for (uint32_t k = 0; k < dim; ++k) {
        if (!isfinite(grad_z[k])) {
            return false;
        }
    }

    *out_inter = inter;
    *out_intra = intra;
    *out_box = box_pen;
    *out_total = total;
    *out_max_viol = max_viol;
    return true;
}

extern "C" __global__ void fd_vina_local_opt_bfgs_thread_f32(
    const float *grid,
    const FdGridHeaderF32 *header,
    const FdLocalOptAtomF32 *atoms,
    const FdTorsionJointU32 *joints,
    const uint32_t *moving_atoms,
    const FdIntraPairU32 *pairs,
    const FdVinaWeightsF32 *weights,
    const FdLocalOptConfigF32 *config,
    const FdVec3F32 *in_trans,
    const FdVec4F32 *in_quat,
    const float *in_torsions,
    FdVec3F32 *out_trans,
    FdVec4F32 *out_quat,
    float *out_torsions,
    FdLocalOptSummaryF32 *out_summary,
    FdVec3F32 *work_coords,
    FdVec3F32 *work_atom_grads,
    float *work_vecs,
    float *work_hessian,
    uint32_t num_atoms,
    uint32_t num_torsions,
    uint32_t num_pairs,
    uint32_t num_poses) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose >= num_poses) {
        return;
    }

    const FdGridHeaderF32 hdr = *header;
    const FdVinaWeightsF32 w = *weights;
    const FdLocalOptConfigF32 cfg = *config;
    const uint32_t dim = 6u + num_torsions;

    const FdVec3F32 t0 = in_trans[pose];
    FdVec4F32 q0 = in_quat[pose];
    const float *theta0 = in_torsions + pose * (uint64_t)num_torsions;

    FdVec3F32 *coords = work_coords + pose * (uint64_t)num_atoms;
    FdVec3F32 *atom_grads = work_atom_grads + pose * (uint64_t)num_atoms;
    float *vecs = work_vecs + pose * (uint64_t)(8u * dim);
    float *z = vecs;
    float *z_trial = vecs + dim;
    float *grad = vecs + 2u * dim;
    float *grad_trial = vecs + 3u * dim;
    float *direction = vecs + 4u * dim;
    float *s_vec = vecs + 5u * dim;
    float *y_vec = vecs + 6u * dim;
    float *hy_vec = vecs + 7u * dim;
    float *hessian = work_hessian + pose * (uint64_t)dim * (uint64_t)dim;

    if (!isfinite(t0.x) || !isfinite(t0.y) || !isfinite(t0.z) || !quat_normalize(&q0)) {
        out_trans[pose] = t0;
        out_quat[pose] = in_quat[pose];
        for (uint32_t j = 0; j < num_torsions; ++j) {
            out_torsions[pose * (uint64_t)num_torsions + j] = theta0[j];
        }
        out_summary[pose] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u, 0u, FD_OPT_NUMERICAL_FAILURE};
        return;
    }

    for (uint32_t k = 0; k < dim; ++k) {
        z[k] = 0.0f;
    }
    reset_identity(hessian, dim);

    float inter = 0.0f, intra = 0.0f, box_pen = 0.0f, total = 0.0f, max_viol = 0.0f;
    uint32_t iterations = 0u;
    uint32_t evaluations = 1u;
    uint32_t line_search_steps = 0u;
    uint32_t status = FD_OPT_NUMERICAL_FAILURE;

    if (!eval_chart_pose(grid, hdr, atoms, joints, moving_atoms, pairs, w, cfg,
                         t0, q0, theta0, z, num_atoms, num_torsions, num_pairs,
                         coords, atom_grads, grad,
                         &inter, &intra, &box_pen, &total, &max_viol)) {
        out_trans[pose] = t0;
        out_quat[pose] = q0;
        for (uint32_t j = 0; j < num_torsions; ++j) {
            out_torsions[pose * (uint64_t)num_torsions + j] = wrap_angle_pi_f32(theta0[j]);
        }
        out_summary[pose] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, evaluations, 0u, FD_OPT_NUMERICAL_FAILURE};
        return;
    }

    float grad_norm = vec_norm(grad, dim);
    while (true) {
        grad_norm = vec_norm(grad, dim);
        if (!isfinite(grad_norm)) {
            status = FD_OPT_NUMERICAL_FAILURE;
            break;
        }
        if (grad_norm <= cfg.gradient_tolerance) {
            status = FD_OPT_CONVERGED;
            break;
        }
        if (iterations >= cfg.max_iterations) {
            status = FD_OPT_MAX_ITERATIONS;
            break;
        }
        if (evaluations >= cfg.max_evaluations) {
            status = FD_OPT_MAX_EVALUATIONS;
            break;
        }

        // direction = -H * grad
        bool dir_ok = true;
        for (uint32_t i = 0; i < dim; ++i) {
            float sum = 0.0f;
            const float *row = hessian + i * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                sum += row[j] * grad[j];
            }
            direction[i] = -sum;
            if (!isfinite(direction[i])) {
                dir_ok = false;
            }
        }
        float dir_deriv = dir_ok ? vec_dot(grad, direction, dim) : 0.0f;
        if (!dir_ok || !isfinite(dir_deriv) || dir_deriv >= 0.0f) {
            reset_identity(hessian, dim);
            for (uint32_t i = 0; i < dim; ++i) {
                direction[i] = -grad[i];
            }
            dir_deriv = vec_dot(grad, direction, dim);
        }
        if (!isfinite(dir_deriv) || dir_deriv >= 0.0f) {
            status = FD_OPT_NUMERICAL_FAILURE;
            break;
        }

        float step = cfg.initial_step;
        bool accepted = false;
        float t_inter = 0.0f, t_intra = 0.0f, t_box = 0.0f, t_total = 0.0f, t_viol = 0.0f;

        for (uint32_t ls = 0; ls < cfg.max_line_search_steps; ++ls) {
            if (step < cfg.min_step) {
                break;
            }
            if (evaluations >= cfg.max_evaluations) {
                break;
            }
            line_search_steps += 1u;

            bool trial_finite = true;
            bool any_changed = false;
            for (uint32_t k = 0; k < dim; ++k) {
                const float cand = z[k] + step * direction[k];
                z_trial[k] = cand;
                if (!isfinite(cand)) {
                    trial_finite = false;
                }
                if (cand != z[k]) {
                    any_changed = true;
                }
            }
            const float phi_norm = trial_finite
                ? sqrtf(z_trial[3] * z_trial[3] + z_trial[4] * z_trial[4] + z_trial[5] * z_trial[5])
                : 0.0f;
            const bool chart_ok = trial_finite && any_changed && isfinite(phi_norm) &&
                (phi_norm < cfg.max_chart_rotation_rad);

            if (chart_ok) {
                evaluations += 1u;
                if (eval_chart_pose(grid, hdr, atoms, joints, moving_atoms, pairs, w, cfg,
                                    t0, q0, theta0, z_trial, num_atoms, num_torsions, num_pairs,
                                    coords, atom_grads, grad_trial,
                                    &t_inter, &t_intra, &t_box, &t_total, &t_viol)) {
                    const float armijo_bound = total + cfg.armijo_c1 * step * dir_deriv;
                    if (isfinite(armijo_bound) && t_total <= armijo_bound) {
                        accepted = true;
                        break;
                    }
                }
            }
            step *= cfg.backtrack_factor;
        }

        if (!accepted) {
            status = (evaluations >= cfg.max_evaluations)
                ? FD_OPT_MAX_EVALUATIONS
                : FD_OPT_LINE_SEARCH_FAILED;
            break;
        }

        // Curvature update: s = z_trial - z, y = grad_trial - grad.
        for (uint32_t k = 0; k < dim; ++k) {
            s_vec[k] = z_trial[k] - z[k];
            y_vec[k] = grad_trial[k] - grad[k];
        }
        const float ys = vec_dot(y_vec, s_vec, dim);
        const float norm_s = vec_norm(s_vec, dim);
        const float norm_y = vec_norm(y_vec, dim);
        const float curvature_floor = 1e-7f * norm_s * norm_y;
        if (!isfinite(ys) || !isfinite(curvature_floor) || ys <= 0.0f || ys <= curvature_floor) {
            reset_identity(hessian, dim);
        } else {
            for (uint32_t i = 0; i < dim; ++i) {
                float sum = 0.0f;
                const float *row = hessian + i * dim;
                for (uint32_t j = 0; j < dim; ++j) {
                    sum += row[j] * y_vec[j];
                }
                hy_vec[i] = sum;
            }
            const float yhy = vec_dot(y_vec, hy_vec, dim);
            const float coeff = (1.0f + yhy / ys) / ys;
            if (!isfinite(yhy) || !isfinite(coeff)) {
                reset_identity(hessian, dim);
            } else {
                bool h_finite = true;
                for (uint32_t i = 0; i < dim; ++i) {
                    float *row = hessian + i * dim;
                    const float si = s_vec[i];
                    const float hyi = hy_vec[i];
                    for (uint32_t j = 0; j < dim; ++j) {
                        const float updated = row[j] + coeff * si * s_vec[j] -
                            (hyi * s_vec[j] + si * hy_vec[j]) / ys;
                        row[j] = updated;
                        if (!isfinite(updated)) {
                            h_finite = false;
                        }
                    }
                }
                if (!h_finite) {
                    reset_identity(hessian, dim);
                }
            }
        }

        // Commit accepted checkpoint.
        for (uint32_t k = 0; k < dim; ++k) {
            z[k] = z_trial[k];
            grad[k] = grad_trial[k];
        }
        inter = t_inter;
        intra = t_intra;
        box_pen = t_box;
        total = t_total;
        max_viol = t_viol;
        iterations += 1u;
    }

    // Reconstruct final accepted pose from z.
    FdVec4F32 q_delta = {1.0f, 0.0f, 0.0f, 0.0f};
    FdVec4F32 q_out = q0;
    if (quat_exp(z[3], z[4], z[5], &q_delta)) {
        FdVec4F32 q_prod = quat_mul(q_delta, q0);
        if (quat_normalize(&q_prod)) {
            q_out = q_prod;
        }
    }
    out_trans[pose] = {t0.x + z[0], t0.y + z[1], t0.z + z[2], 0.0f};
    out_quat[pose] = q_out;
    for (uint32_t j = 0; j < num_torsions; ++j) {
        out_torsions[pose * (uint64_t)num_torsions + j] = wrap_angle_pi_f32(theta0[j] + z[6u + j]);
    }
    out_summary[pose] = {
        inter,
        intra,
        box_pen,
        total,
        grad_norm,
        max_viol,
        iterations,
        evaluations,
        line_search_steps,
        status,
    };
}
