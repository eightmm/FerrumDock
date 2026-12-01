#include "fd_cuda_abi.h"
#if !defined(__CUDACC_RTC__)
#include <math.h>
#endif

/* Batched fixed-chart local optimizers, one pose per thread. Every entry point
 * shares one parameter list and the work buffer layout below:
 *   work_vecs:    8 * (6 + num_torsions) floats per pose
 *   work_hessian: FD_LOCAL_OPT_AUX_STRIDE(6 + num_torsions) floats per pose
 * OPT-00 BFGS, OPT-01 L-BFGS, OPT-02 cautious L-BFGS and OPT-03 ADADELTA are
 * separate experiments; none changes another's update rule. */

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

/* Profile-dispatched pair term, kept in lockstep with fd-scoring profiles.rs
 * (Vina: gauss1 width 0.5, gauss2 offset 3 width 2, hydrophobic 0.5..1.5,
 * H-bond -0.7..0; Vinardo: gauss1 width 0.8, no gauss2, hydrophobic 0..2.5,
 * H-bond -0.6..0). Ramp kinks report the plateau (zero) derivative. */
__device__ static FdPairEvalOutF32 pair_eval(const FdLocalOptAtomF32 &a,
                                             const FdLocalOptAtomF32 &b,
                                             const FdVec3F32 &pa,
                                             const FdVec3F32 &pb,
                                             const FdVinaWeightsF32 &w,
                                             uint32_t profile_id) {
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
        const float d2 = d * d;
        if (!isfinite(d) || !isfinite(d2)) {
            result.status = FD_PAIR_NONFINITE;
            return result;
        }
        const bool hydrophobic = (a.flags & b.flags & FD_HYDROPHOBIC) != 0u;
        const bool hbond = ((a.flags & FD_DONOR) && (b.flags & FD_ACCEPTOR)) ||
                           ((b.flags & FD_DONOR) && (a.flags & FD_ACCEPTOR));
        float e, deriv;
        if (profile_id == FD_PROFILE_VINARDO) {
            const float g1 = expf(-1.5625f * d2);
            e = w.gauss1 * g1;
            deriv = w.gauss1 * (-3.125f * d * g1);
            if (d < 0.0f) {
                e += w.repulsion * d2;
                deriv += w.repulsion * 2.0f * d;
            }
            if (hydrophobic) {
                if (d <= 0.0f) {
                    e += w.hydrophobic;
                } else if (d < 2.5f) {
                    e += w.hydrophobic * ((2.5f - d) / 2.5f);
                    deriv -= w.hydrophobic / 2.5f;
                }
            }
            if (hbond) {
                if (d <= -0.6f) {
                    e += w.hydrogen_bond;
                } else if (d < 0.0f) {
                    e += w.hydrogen_bond * (-d / 0.6f);
                    deriv -= w.hydrogen_bond / 0.6f;
                }
            }
        } else {
            const float q = d - 3.0f;
            const float q2 = q * q;
            if (!isfinite(q) || !isfinite(q2)) {
                result.status = FD_PAIR_NONFINITE;
                return result;
            }
            const float g1 = expf(-4.0f * d2), g2 = expf(-0.25f * q2);
            e = w.gauss1 * g1 + w.gauss2 * g2;
            deriv = w.gauss1 * (-8.0f * d * g1) + w.gauss2 * (-0.5f * q * g2);
            if (d < 0.0f) {
                e += w.repulsion * d2;
                deriv += w.repulsion * 2.0f * d;
            }
            if (hydrophobic) {
                if (d <= 0.5f) {
                    e += w.hydrophobic;
                } else if (d < 1.5f) {
                    e += w.hydrophobic * (1.5f - d);
                    deriv -= w.hydrophobic;
                }
            }
            if (hbond) {
                if (d <= -0.7f) {
                    e += w.hydrogen_bond;
                } else if (d < 0.0f) {
                    e += w.hydrogen_bond * (-d / 0.7f);
                    deriv -= w.hydrogen_bond / 0.7f;
                }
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
                                             coords[pair.atom_a], coords[pair.atom_b], weights,
                                             cfg.profile_id);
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

typedef struct {
    float inter, intra, box, total, viol;
} OptEval;

/* Per-pose read-only state shared by every optimizer variant. */
typedef struct {
    const float *grid;
    FdGridHeaderF32 hdr;
    const FdLocalOptAtomF32 *atoms;
    const FdTorsionJointU32 *joints;
    const uint32_t *moving_atoms;
    const FdIntraPairU32 *pairs;
    FdVinaWeightsF32 w;
    FdLocalOptConfigF32 cfg;
    FdVec3F32 t0;
    FdVec4F32 q0;
    const float *theta0;
    uint32_t num_atoms, num_torsions, num_pairs, dim;
    FdVec3F32 *coords;
    FdVec3F32 *atom_grads;
} OptCtx;

__device__ static bool ctx_eval(const OptCtx &c, const float *z, float *grad, OptEval *out) {
    return eval_chart_pose(c.grid, c.hdr, c.atoms, c.joints, c.moving_atoms, c.pairs, c.w, c.cfg,
                           c.t0, c.q0, c.theta0, z, c.num_atoms, c.num_torsions, c.num_pairs,
                           c.coords, c.atom_grads, grad,
                           &out->inter, &out->intra, &out->box, &out->total, &out->viol);
}

/* Fill z_trial = z + step * direction; report finiteness, change and chart domain. */
__device__ static bool make_trial(const OptCtx &c, const float *z, const float *direction,
                                  float step, float *z_trial, bool *any_changed) {
    bool finite = true;
    *any_changed = false;
    for (uint32_t k = 0; k < c.dim; ++k) {
        const float cand = z[k] + step * direction[k];
        z_trial[k] = cand;
        if (!isfinite(cand)) finite = false;
        if (cand != z[k]) *any_changed = true;
    }
    if (!finite) return false;
    const float phi_norm = sqrtf(z_trial[3] * z_trial[3] + z_trial[4] * z_trial[4] +
                                 z_trial[5] * z_trial[5]);
    return isfinite(phi_norm) && phi_norm < c.cfg.max_chart_rotation_rad;
}

__device__ static void write_failure(const OptCtx &c, uint64_t pose, FdVec4F32 q_out,
                                     bool wrap, uint32_t evaluations,
                                     FdVec3F32 *out_trans, FdVec4F32 *out_quat,
                                     float *out_torsions, FdLocalOptSummaryF32 *out_summary) {
    out_trans[pose] = c.t0;
    out_quat[pose] = q_out;
    for (uint32_t j = 0; j < c.num_torsions; ++j) {
        const float t = c.theta0[j];
        out_torsions[pose * (uint64_t)c.num_torsions + j] = wrap ? wrap_angle_pi_f32(t) : t;
    }
    out_summary[pose] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, evaluations, 0u,
                         FD_OPT_NUMERICAL_FAILURE};
}

__device__ static void write_result(const OptCtx &c, uint64_t pose, const float *z,
                                    const OptEval &e, float grad_norm, uint32_t iterations,
                                    uint32_t evaluations, uint32_t line_search_steps,
                                    uint32_t status, FdVec3F32 *out_trans, FdVec4F32 *out_quat,
                                    float *out_torsions, FdLocalOptSummaryF32 *out_summary) {
    FdVec4F32 q_delta = {1.0f, 0.0f, 0.0f, 0.0f};
    FdVec4F32 q_out = c.q0;
    if (quat_exp(z[3], z[4], z[5], &q_delta)) {
        FdVec4F32 q_prod = quat_mul(q_delta, c.q0);
        if (quat_normalize(&q_prod)) {
            q_out = q_prod;
        }
    }
    out_trans[pose] = {c.t0.x + z[0], c.t0.y + z[1], c.t0.z + z[2], 0.0f};
    out_quat[pose] = q_out;
    for (uint32_t j = 0; j < c.num_torsions; ++j) {
        out_torsions[pose * (uint64_t)c.num_torsions + j] =
            wrap_angle_pi_f32(c.theta0[j] + z[6u + j]);
    }
    out_summary[pose] = {e.inter, e.intra, e.box, e.total, grad_norm, e.viol,
                         iterations, evaluations, line_search_steps, status};
}

#define FD_LOCAL_OPT_PARAMS                                                              \
    const float *grid, const FdGridHeaderF32 *header, const FdLocalOptAtomF32 *atoms,    \
        const FdTorsionJointU32 *joints, const uint32_t *moving_atoms,                   \
        const FdIntraPairU32 *pairs, const FdVinaWeightsF32 *weights,                    \
        const FdLocalOptConfigF32 *config, const FdVec3F32 *in_trans,                    \
        const FdVec4F32 *in_quat, const float *in_torsions, FdVec3F32 *out_trans,        \
        FdVec4F32 *out_quat, float *out_torsions, FdLocalOptSummaryF32 *out_summary,     \
        FdVec3F32 *work_coords, FdVec3F32 *work_atom_grads, float *work_vecs,            \
        float *work_hessian, uint32_t num_atoms, uint32_t num_torsions,                  \
        uint32_t num_pairs, uint32_t num_poses

/* Shared prologue: bind per-pose state, validate the start pose and evaluate
 * z = 0. Returns false after writing a NUMERICAL_FAILURE summary. */
__device__ static bool opt_begin(OptCtx *c, uint64_t pose, float **vecs, float **aux,
                                 OptEval *e0, FD_LOCAL_OPT_PARAMS) {
    c->grid = grid;
    c->hdr = *header;
    c->atoms = atoms;
    c->joints = joints;
    c->moving_atoms = moving_atoms;
    c->pairs = pairs;
    c->w = *weights;
    c->cfg = *config;
    c->t0 = in_trans[pose];
    c->q0 = in_quat[pose];
    c->theta0 = in_torsions + pose * (uint64_t)num_torsions;
    c->num_atoms = num_atoms;
    c->num_torsions = num_torsions;
    c->num_pairs = num_pairs;
    c->dim = 6u + num_torsions;
    c->coords = work_coords + pose * (uint64_t)num_atoms;
    c->atom_grads = work_atom_grads + pose * (uint64_t)num_atoms;
    *vecs = work_vecs + pose * (uint64_t)(8u * c->dim);
    *aux = work_hessian + pose * FD_LOCAL_OPT_AUX_STRIDE(c->dim);
    (void)num_poses;
    if (!isfinite(c->t0.x) || !isfinite(c->t0.y) || !isfinite(c->t0.z) ||
        !quat_normalize(&c->q0)) {
        write_failure(*c, pose, in_quat[pose], false, 0u, out_trans, out_quat, out_torsions,
                      out_summary);
        return false;
    }
    float *z = *vecs;
    float *grad = *vecs + 2u * c->dim;
    for (uint32_t k = 0; k < c->dim; ++k) {
        z[k] = 0.0f;
    }
    if (!ctx_eval(*c, z, grad, e0)) {
        write_failure(*c, pose, c->q0, true, 1u, out_trans, out_quat, out_torsions,
                      out_summary);
        return false;
    }
    return true;
}

#define FD_LOCAL_OPT_ARGS                                                                \
    grid, header, atoms, joints, moving_atoms, pairs, weights, config, in_trans, in_quat, \
        in_torsions, out_trans, out_quat, out_torsions, out_summary, work_coords,         \
        work_atom_grads, work_vecs, work_hessian, num_atoms, num_torsions, num_pairs,     \
        num_poses

/* OPT-00: dense inverse-Hessian BFGS with Armijo backtracking. */
extern "C" __global__ void fd_vina_local_opt_bfgs_thread_f32(FD_LOCAL_OPT_PARAMS) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose >= num_poses) {
        return;
    }
    OptCtx c;
    float *vecs, *hessian;
    OptEval cur;
    if (!opt_begin(&c, pose, &vecs, &hessian, &cur, FD_LOCAL_OPT_ARGS)) {
        return;
    }
    const FdLocalOptConfigF32 &cfg = c.cfg;
    const uint32_t dim = c.dim;
    float *z = vecs;
    float *z_trial = vecs + dim;
    float *grad = vecs + 2u * dim;
    float *grad_trial = vecs + 3u * dim;
    float *direction = vecs + 4u * dim;
    float *s_vec = vecs + 5u * dim;
    float *y_vec = vecs + 6u * dim;
    float *hy_vec = vecs + 7u * dim;
    reset_identity(hessian, dim);

    uint32_t iterations = 0u;
    uint32_t evaluations = 1u;
    uint32_t line_search_steps = 0u;
    uint32_t status = FD_OPT_NUMERICAL_FAILURE;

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
        OptEval trial = {};
        for (uint32_t ls = 0; ls < cfg.max_line_search_steps; ++ls) {
            if (step < cfg.min_step || evaluations >= cfg.max_evaluations) {
                break;
            }
            line_search_steps += 1u;
            bool any_changed;
            const bool chart_ok = make_trial(c, z, direction, step, z_trial, &any_changed);
            if (chart_ok && any_changed) {
                evaluations += 1u;
                if (ctx_eval(c, z_trial, grad_trial, &trial)) {
                    const float armijo_bound = cur.total + cfg.armijo_c1 * step * dir_deriv;
                    if (isfinite(armijo_bound) && trial.total <= armijo_bound) {
                        accepted = true;
                        break;
                    }
                }
            }
            step *= cfg.backtrack_factor;
        }

        if (!accepted) {
            status = (evaluations >= cfg.max_evaluations) ? FD_OPT_MAX_EVALUATIONS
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
        cur = trial;
        iterations += 1u;
    }
    write_result(c, pose, z, cur, grad_norm, iterations, evaluations, line_search_steps, status,
                 out_trans, out_quat, out_torsions, out_summary);
}

/* Two-loop recursion over the s/y ring (oldest at head) into direction = -H g.
 * gamma = s'y / y'y of the newest pair, or 1 when not finite and positive. */
__device__ static void lbfgs_direction(const float *grad, uint32_t dim, const float *s_ring,
                                       const float *y_ring, const float *rho, float *alpha,
                                       uint32_t head, uint32_t count, uint32_t cap,
                                       float *q) {
    for (uint32_t k = 0; k < dim; ++k) {
        q[k] = grad[k];
    }
    for (uint32_t n = count; n > 0; --n) {
        const uint32_t slot = (head + n - 1u) % cap;
        const float a = rho[slot] * vec_dot(s_ring + slot * dim, q, dim);
        alpha[slot] = a;
        const float *y = y_ring + slot * dim;
        for (uint32_t k = 0; k < dim; ++k) {
            q[k] -= a * y[k];
        }
    }
    float gamma = 1.0f;
    if (count > 0u) {
        const uint32_t newest = (head + count - 1u) % cap;
        const float *s = s_ring + newest * dim;
        const float *y = y_ring + newest * dim;
        const float g = vec_dot(s, y, dim) / vec_dot(y, y, dim);
        if (isfinite(g) && g > 0.0f) {
            gamma = g;
        }
    }
    for (uint32_t k = 0; k < dim; ++k) {
        q[k] *= gamma;
    }
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t slot = (head + n) % cap;
        const float beta = rho[slot] * vec_dot(y_ring + slot * dim, q, dim);
        const float *s = s_ring + slot * dim;
        for (uint32_t k = 0; k < dim; ++k) {
            q[k] += s[k] * (alpha[slot] - beta);
        }
    }
    for (uint32_t k = 0; k < dim; ++k) {
        q[k] = -q[k];
    }
}

/* OPT-01 (cautious = false): L-BFGS with Armijo backtracking; a pair enters the
 * history when s'y > 1e-7 ||s|| ||y|| (FP32 floor, as OPT-00).
 * OPT-02 (cautious = true): cautious update s'y > cautious_eps ||g|| ||s||^2 and
 * a weak-Wolfe bracketing search (expand by 2 up to max_step, bisect after a
 * failure). If no trial meets Armijo and curvature, the lowest-energy Armijo
 * trial is accepted without a curvature guarantee (fd-optim OPT-02 fallback).
 * Trials outside the rotation chart are not evaluated and count as failures. */
__device__ static void lbfgs_body(bool cautious, uint64_t pose, FD_LOCAL_OPT_PARAMS) {
    OptCtx c;
    float *vecs, *aux;
    OptEval cur;
    if (!opt_begin(&c, pose, &vecs, &aux, &cur, FD_LOCAL_OPT_ARGS)) {
        return;
    }
    const FdLocalOptConfigF32 &cfg = c.cfg;
    const uint32_t dim = c.dim;
    const uint32_t cap = cfg.lbfgs_history;
    float *z = vecs;
    float *z_trial = vecs + dim;
    float *grad = vecs + 2u * dim;
    float *grad_trial = vecs + 3u * dim;
    float *direction = vecs + 4u * dim;
    float *best_z = vecs + 5u * dim;
    float *best_grad = vecs + 6u * dim;
    float *s_ring = aux;
    float *y_ring = aux + FD_LBFGS_MAX_HISTORY * dim;
    float *rho = aux + 2u * FD_LBFGS_MAX_HISTORY * dim;
    float *alpha = rho + FD_LBFGS_MAX_HISTORY;
    uint32_t head = 0u, count = 0u;

    uint32_t iterations = 0u;
    uint32_t evaluations = 1u;
    uint32_t line_search_steps = 0u;
    uint32_t status = FD_OPT_NUMERICAL_FAILURE;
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
        lbfgs_direction(grad, dim, s_ring, y_ring, rho, alpha, head, count, cap, direction);
        bool dir_ok = true;
        for (uint32_t k = 0; k < dim; ++k) {
            if (!isfinite(direction[k])) dir_ok = false;
        }
        float slope = dir_ok ? vec_dot(grad, direction, dim) : 0.0f;
        if (!dir_ok || !isfinite(slope) || slope >= 0.0f) {
            head = 0u;
            count = 0u;
            for (uint32_t k = 0; k < dim; ++k) {
                direction[k] = -grad[k];
            }
            slope = vec_dot(grad, direction, dim);
        }
        if (!isfinite(slope) || slope >= 0.0f) {
            status = FD_OPT_NUMERICAL_FAILURE;
            break;
        }

        float step = cfg.initial_step;
        float lo = 0.0f, hi = 0.0f;
        bool has_hi = false;
        bool accepted = false;
        bool has_best = false;
        OptEval trial = {}, best = {};
        for (uint32_t ls = 0; ls < cfg.max_line_search_steps; ++ls) {
            if (step < cfg.min_step || evaluations >= cfg.max_evaluations) {
                break;
            }
            line_search_steps += 1u;
            bool any_changed;
            const bool chart_ok = make_trial(c, z, direction, step, z_trial, &any_changed);
            bool armijo = false;
            if (chart_ok && any_changed) {
                evaluations += 1u;
                if (ctx_eval(c, z_trial, grad_trial, &trial)) {
                    const float bound = cur.total + cfg.armijo_c1 * step * slope;
                    armijo = isfinite(bound) && trial.total <= bound;
                    if (armijo) {
                        if (!cautious ||
                            vec_dot(grad_trial, direction, dim) >= cfg.curvature_c2 * slope) {
                            accepted = true;
                            break;
                        }
                        if (!has_best || trial.total < best.total) {
                            has_best = true;
                            best = trial;
                            for (uint32_t k = 0; k < dim; ++k) {
                                best_z[k] = z_trial[k];
                                best_grad[k] = grad_trial[k];
                            }
                        }
                    }
                }
            }
            if (!cautious) {
                step *= cfg.backtrack_factor;
                continue;
            }
            const bool unchanged = !any_changed && chart_ok;
            if (armijo || unchanged) {
                lo = step;
            } else {
                hi = step;
                has_hi = true;
            }
            const float next = has_hi ? lo + (hi - lo) * 0.5f : fminf(step * 2.0f, cfg.max_step);
            if (next == step || (has_hi && (next == lo || next == hi))) {
                break;
            }
            step = next;
        }
        if (!accepted && has_best) {
            accepted = true;
            trial = best;
            for (uint32_t k = 0; k < dim; ++k) {
                z_trial[k] = best_z[k];
                grad_trial[k] = best_grad[k];
            }
        }
        if (!accepted) {
            status = (evaluations >= cfg.max_evaluations) ? FD_OPT_MAX_EVALUATIONS
                                                          : FD_OPT_LINE_SEARCH_FAILED;
            break;
        }

        // s and y are staged in the free best_* buffers before entering the ring.
        float *s_vec = best_z;
        float *y_vec = best_grad;
        for (uint32_t k = 0; k < dim; ++k) {
            s_vec[k] = z_trial[k] - z[k];
            y_vec[k] = grad_trial[k] - grad[k];
        }
        const float sy = vec_dot(s_vec, y_vec, dim);
        const float norm_s = vec_norm(s_vec, dim);
        const float floor = cautious ? cfg.cautious_eps * grad_norm * norm_s * norm_s
                                     : 1e-7f * norm_s * vec_norm(y_vec, dim);
        const float inv = 1.0f / sy;
        if (isfinite(sy) && isfinite(floor) && sy > floor && sy > 0.0f && isfinite(inv)) {
            uint32_t slot;
            if (count == cap) {
                slot = head;
                head = (head + 1u) % cap;
            } else {
                slot = (head + count) % cap;
                count += 1u;
            }
            for (uint32_t k = 0; k < dim; ++k) {
                s_ring[slot * dim + k] = s_vec[k];
                y_ring[slot * dim + k] = y_vec[k];
            }
            rho[slot] = inv;
        }
        for (uint32_t k = 0; k < dim; ++k) {
            z[k] = z_trial[k];
            grad[k] = grad_trial[k];
        }
        cur = trial;
        iterations += 1u;
    }
    write_result(c, pose, z, cur, grad_norm, iterations, evaluations, line_search_steps, status,
                 out_trans, out_quat, out_torsions, out_summary);
}

extern "C" __global__ void fd_vina_local_opt_lbfgs_thread_f32(FD_LOCAL_OPT_PARAMS) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose < num_poses) {
        lbfgs_body(false, pose, FD_LOCAL_OPT_ARGS);
    }
}

extern "C" __global__ void fd_vina_local_opt_cautious_lbfgs_thread_f32(FD_LOCAL_OPT_PARAMS) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose < num_poses) {
        lbfgs_body(true, pose, FD_LOCAL_OPT_ARGS);
    }
}

/* OPT-03: ADADELTA with a step-norm cap and no line search (fd-optim OPT-03).
 * Updates continue from the current iterate; the returned state is the lowest
 * energy valid state seen (ties: smaller gradient norm). A non-finite, unchanged
 * or out-of-chart candidate, or a failed evaluation, stops with
 * LINE_SEARCH_FAILED; accumulator overflow stops with NUMERICAL_FAILURE, still
 * returning the best state. line_search_steps is always zero. */
extern "C" __global__ void fd_vina_local_opt_adadelta_thread_f32(FD_LOCAL_OPT_PARAMS) {
    const uint64_t pose = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pose >= num_poses) {
        return;
    }
    OptCtx c;
    float *vecs, *aux;
    OptEval cur;
    if (!opt_begin(&c, pose, &vecs, &aux, &cur, FD_LOCAL_OPT_ARGS)) {
        return;
    }
    const FdLocalOptConfigF32 &cfg = c.cfg;
    const uint32_t dim = c.dim;
    float *z = vecs;
    float *z_trial = vecs + dim;
    float *grad = vecs + 2u * dim;
    float *grad_trial = vecs + 3u * dim;
    float *delta = vecs + 4u * dim;
    float *eg = vecs + 5u * dim;
    float *edx = vecs + 6u * dim;
    float *best_z = vecs + 7u * dim;
    const float rho = cfg.adadelta_rho;
    const float eps = cfg.adadelta_eps;
    for (uint32_t k = 0; k < dim; ++k) {
        eg[k] = 0.0f;
        edx[k] = 0.0f;
        best_z[k] = z[k];
    }
    uint32_t iterations = 0u;
    uint32_t evaluations = 1u;
    uint32_t status = FD_OPT_NUMERICAL_FAILURE;
    float grad_norm = vec_norm(grad, dim);
    OptEval best = cur;
    float best_norm = grad_norm;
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
        bool overflow = false;
        for (uint32_t k = 0; k < dim; ++k) {
            eg[k] = rho * eg[k] + (1.0f - rho) * grad[k] * grad[k];
            if (!isfinite(eg[k]) || !isfinite(edx[k])) {
                overflow = true;
            }
            delta[k] = -sqrtf((edx[k] + eps) / (eg[k] + eps)) * grad[k];
        }
        if (overflow) {
            status = FD_OPT_NUMERICAL_FAILURE;
            break;
        }
        const float size = vec_norm(delta, dim);
        if (!isfinite(size)) {
            status = FD_OPT_LINE_SEARCH_FAILED;
            break;
        }
        if (size > cfg.adadelta_max_step_norm) {
            const float scale = cfg.adadelta_max_step_norm / size;
            for (uint32_t k = 0; k < dim; ++k) {
                delta[k] *= scale;
            }
        }
        bool any_changed;
        const bool chart_ok = make_trial(c, z, delta, 1.0f, z_trial, &any_changed);
        if (!chart_ok || !any_changed) {
            status = FD_OPT_LINE_SEARCH_FAILED;
            break;
        }
        evaluations += 1u;
        OptEval trial;
        if (!ctx_eval(c, z_trial, grad_trial, &trial)) {
            status = FD_OPT_LINE_SEARCH_FAILED;
            break;
        }
        for (uint32_t k = 0; k < dim; ++k) {
            edx[k] = rho * edx[k] + (1.0f - rho) * delta[k] * delta[k];
            if (!isfinite(edx[k])) {
                overflow = true;
            }
        }
        if (overflow) {
            status = FD_OPT_NUMERICAL_FAILURE;
            break;
        }
        for (uint32_t k = 0; k < dim; ++k) {
            z[k] = z_trial[k];
            grad[k] = grad_trial[k];
        }
        cur = trial;
        iterations += 1u;
        const float norm = vec_norm(grad, dim);
        if (cur.total < best.total || (cur.total == best.total && norm < best_norm)) {
            best = cur;
            best_norm = norm;
            for (uint32_t k = 0; k < dim; ++k) {
                best_z[k] = z[k];
            }
        }
    }
    if (status == FD_OPT_CONVERGED && !(best_norm <= cfg.gradient_tolerance)) {
        status = FD_OPT_BEST_STATE_NOT_CONVERGED;
    } else if (best_norm <= cfg.gradient_tolerance) {
        status = FD_OPT_CONVERGED;
    }
    write_result(c, pose, best_z, best, best_norm, iterations, evaluations, 0u, status,
                 out_trans, out_quat, out_torsions, out_summary);
}
