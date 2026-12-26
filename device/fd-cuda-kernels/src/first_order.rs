// Standalone fixed-chart research kernels. D maps displacement variables to
// chart coordinates (z = D u); gradients in u are D g. Freeze D at the start.
#[inline(never)]
unsafe fn inverse_lever(c: &OptCtx, k: usize) -> f32 {
    if k < 3 {
        return 1.0;
    }
    let mut x = c.cfg.pivot_x + c.t0.x;
    let mut y = c.cfg.pivot_y + c.t0.y;
    let mut z = c.cfg.pivot_z + c.t0.z;
    let mut ax = if k == 3 { 1.0 } else { 0.0 };
    let mut ay = if k == 4 { 1.0 } else { 0.0 };
    let mut az = if k == 5 { 1.0 } else { 0.0 };
    let mut n = c.num_atoms as usize;
    let mut offset = 0usize;
    if k >= 6 {
        let j = unsafe { *c.joints.add(k - 6) };
        let p = unsafe { *c.coords.add(j.parent_atom as usize) };
        let q = unsafe { *c.coords.add(j.child_atom as usize) };
        x = p.x;
        y = p.y;
        z = p.z;
        ax = q.x - x;
        ay = q.y - y;
        az = q.z - z;
        let len = float::sqrt_rn_f32(ax * ax + ay * ay + az * az);
        if !len.is_finite() || len <= 0.0 {
            return 0.0;
        }
        ax /= len;
        ay /= len;
        az /= len;
        n = j.moving_len as usize;
        offset = j.moving_offset as usize;
    }
    let mut sum = 0.0;
    let mut i = 0;
    while i < n {
        let atom = if k < 6 {
            i
        } else {
            unsafe { *c.moving_atoms.add(offset + i) as usize }
        };
        let p = unsafe { *c.coords.add(atom) };
        let a = ay * (p.z - z) - az * (p.y - y);
        let b = az * (p.x - x) - ax * (p.z - z);
        let d = ax * (p.y - y) - ay * (p.x - x);
        sum += a * a + b * b + d * d;
        i += 1;
    }
    // RMS over the entire ligand, counting stationary atoms as zero; floor
    // at one angstrom to avoid amplifying a nearly axial torsion.
    if !sum.is_finite() {
        return 0.0;
    }
    1.0 / max_f32(1.0, float::sqrt_rn_f32(sum / c.num_atoms as f32))
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn run_first_order<const BLOCK: bool>(
    pose: usize,
    lane: u32,
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdLocalOptConfigF32,
    tin: *const FdVec3F32,
    qin: *const FdVec4F32,
    ain: *const f32,
    tout: *mut FdVec3F32,
    qout: *mut FdVec4F32,
    aout: *mut f32,
    summary: *mut FdLocalOptSummaryF32,
    coords: *mut FdVec3F32,
    grads: *mut FdVec3F32,
    work: *mut f32,
    aux: *mut f32,
    na: u32,
    nt: u32,
    np: u32,
) {
    let cfg = unsafe { *config };
    let offset = pose * na as usize;
    let Some((c, z, _, mut cur)) = (unsafe {
        opt_begin_group::<BLOCK, _>(
            (),
            pose,
            lane,
            grid,
            header,
            atoms,
            joints,
            moving,
            pairs,
            weights,
            cfg,
            tin,
            qin,
            ain,
            tout,
            qout,
            aout,
            summary,
            coords.add(offset),
            grads.add(offset),
            work,
            aux,
            na,
            nt,
            np,
            // The first-order experiment keeps atomic pair accumulation.
            (),
            (),
        )
    }) else {
        return;
    };
    // The separate entry uses the unused history field: low bit BB, bit 1 D.
    let bb = cfg.lbfgs_history & 1 != 0;
    let scaled = cfg.lbfgs_history & 2 != 0;
    let n = c.dim as usize;
    let l = lane as usize;
    let (trial, g, gt, dir, v, scale, best_z) = unsafe {
        (
            z.add(n),
            z.add(2 * n),
            z.add(3 * n),
            z.add(4 * n),
            z.add(5 * n),
            z.add(6 * n),
            z.add(7 * n),
        )
    };
    let mut ok = true;
    let mut k = l;
    while k < n {
        let d = if scaled {
            unsafe { inverse_lever(&c, k) }
        } else {
            1.0
        };
        ok = ok && d > 0.0;
        unsafe {
            *scale.add(k) = d;
            *best_z.add(k) = 0.0;
            *v.add(k) = 0.0;
        }
        k += 32;
    }
    group_sync::<BLOCK>();
    let valid = group_all::<BLOCK>(ok);
    let mut best = cur;
    let mut best_norm = unsafe { vec_norm_group::<BLOCK>(g, c.dim, lane) };
    let mut grad_norm = best_norm;
    let (mut it, mut evals, mut lines) = (0u32, 1u32, 0u32);
    let mut dt = 0.02_f32;
    let mut alpha = 0.1_f32;
    let mut positive = 0u32;
    let mut spectral = cfg.initial_step;
    let status = 'solve: loop {
        if !valid || !grad_norm.is_finite() {
            break FD_OPT_NUMERICAL_FAILURE;
        }
        if grad_norm <= cfg.gradient_tolerance {
            break if best.total < cur.total {
                FD_OPT_BEST_STATE_NOT_CONVERGED
            } else {
                FD_OPT_CONVERGED
            };
        }
        if it >= cfg.max_iterations {
            break FD_OPT_MAX_ITERATIONS;
        }
        if evals >= cfg.max_evaluations {
            break FD_OPT_MAX_EVALUATIONS;
        }
        let mut k = l;
        while k < n {
            unsafe {
                let f = -(*scale.add(k) * *g.add(k));
                *dir.add(k) = f;
                if !bb {
                    *v.add(k) += dt * f;
                }
            }
            k += 32;
        }
        group_sync::<BLOCK>();
        let force = unsafe { vec_norm_group::<BLOCK>(dir, c.dim, lane) };
        if !force.is_finite() || force <= 0.0 {
            break FD_OPT_NUMERICAL_FAILURE;
        }
        let mut step = min_f32(spectral, 0.5 / force);
        if !bb {
            let power = unsafe { vec_dot_group::<BLOCK>(v, dir, c.dim, lane) };
            let speed = unsafe { vec_norm_group::<BLOCK>(v, c.dim, lane) };
            if !power.is_finite() || !speed.is_finite() {
                break FD_OPT_NUMERICAL_FAILURE;
            }
            if power <= 0.0 {
                dt *= 0.5;
                positive = 0;
                alpha = 0.1;
                if dt < 1e-7 {
                    break FD_OPT_LINE_SEARCH_FAILED;
                }
            } else {
                positive += 1;
                if positive > 5 {
                    dt = min_f32(0.2, dt * 1.1);
                    alpha *= 0.99;
                }
            }
            let mut k = l;
            // Order lane zero's v and dir reads before their overwrite.
            if !BLOCK {
                group_sync::<BLOCK>();
            }
            while k < n {
                unsafe {
                    let f = *dir.add(k);
                    *v.add(k) = if power <= 0.0 {
                        dt * f
                    } else {
                        (1.0 - alpha) * *v.add(k) + alpha * (speed / force) * f
                    };
                    *dir.add(k) = *v.add(k);
                }
                k += 32;
            }
            group_sync::<BLOCK>();
            let norm = unsafe { vec_norm_group::<BLOCK>(dir, c.dim, lane) };
            if !(norm > 0.0 && norm.is_finite()) {
                break FD_OPT_NUMERICAL_FAILURE;
            }
            step = min_f32(dt, 0.5 / norm);
        }
        let mut k = l;
        // Both BB and FIRE have just read dir from lane zero.
        if !BLOCK {
            group_sync::<BLOCK>();
        }
        while k < n {
            unsafe {
                *dir.add(k) *= *scale.add(k);
            }
            k += 32;
        }
        group_sync::<BLOCK>();
        let slope = unsafe { vec_dot_group::<BLOCK>(g, dir, c.dim, lane) };
        if !slope.is_finite() || slope >= 0.0 {
            break FD_OPT_NUMERICAL_FAILURE;
        }
        let mut tries = 0;
        let next = loop {
            if evals >= cfg.max_evaluations {
                break 'solve FD_OPT_MAX_EVALUATIONS;
            }
            if tries >= cfg.max_line_search_steps || step < cfg.min_step {
                break 'solve FD_OPT_LINE_SEARCH_FAILED;
            }
            tries += 1;
            lines += 1;
            let (inside, changed) =
                unsafe { make_trial_group::<BLOCK>(&c, lane, z, dir, step, trial) };
            if inside && changed {
                evals += 1;
                if let Some(ev) =
                    unsafe { eval_chart_pose_group::<BLOCK, _>((), &c, lane, trial, gt, (), ()) }
                {
                    if !bb || ev.total <= cur.total + cfg.armijo_c1 * step * slope {
                        break ev;
                    }
                } else if !bb {
                    break 'solve FD_OPT_NUMERICAL_FAILURE;
                }
            }
            step *= cfg.backtrack_factor;
        };
        if bb {
            // BB1 in u coordinates. v and dir are scratch until the next step.
            let mut k = l;
            while k < n {
                unsafe {
                    *v.add(k) = (*trial.add(k) - *z.add(k)) / *scale.add(k);
                    *dir.add(k) = (*gt.add(k) - *g.add(k)) * *scale.add(k);
                }
                k += 32;
            }
            group_sync::<BLOCK>();
            let ss = unsafe { vec_dot_group::<BLOCK>(v, v, c.dim, lane) };
            let sy = unsafe { vec_dot_group::<BLOCK>(v, dir, c.dim, lane) };
            spectral = if sy > 0.0 && (ss / sy).is_finite() {
                max_f32(cfg.min_step, min_f32(cfg.initial_step, ss / sy))
            } else {
                cfg.initial_step
            };
        }
        grad_norm = unsafe { vec_norm_group::<BLOCK>(gt, c.dim, lane) };
        if !grad_norm.is_finite() {
            break FD_OPT_NUMERICAL_FAILURE;
        }
        let improve = next.total <= best.total;
        let mut k = l;
        while k < n {
            unsafe {
                *z.add(k) = *trial.add(k);
                *g.add(k) = *gt.add(k);
                if improve {
                    *best_z.add(k) = *trial.add(k);
                }
            }
            k += 32;
        }
        group_sync::<BLOCK>();
        if improve {
            best = next;
            best_norm = grad_norm;
        }
        cur = next;
        it += 1;
    };
    if lane == 0 {
        unsafe {
            write_result(
                &c, pose, best_z, best, best_norm, it, evals, lines, status, tout, qout, aout,
                summary,
            );
        }
    }
}
