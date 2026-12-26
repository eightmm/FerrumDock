// Included in local_opt. Separate launch: MC warps may retire independently,
// so a block barrier in the MC proposal loop would be incorrect. One four-warp
// block per ladder. The last two pointers name one T*ln(u) per potential left
// endpoint, and one outcome per destination. Never publish a swapped best.
#[cuda_device::kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_steric_exchange_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving: *const u32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    config: *const FdMcConfigF32,
    states: *mut FdMcChainStateF32,
    trans: *mut FdVec3F32,
    quat: *mut FdVec4F32,
    tors: *mut f32,
    _best_t: *mut FdVec3F32,
    _best_q: *mut FdVec4F32,
    _best_angles: *mut f32,
    _in_t: *mut FdVec3F32,
    _in_q: *mut FdVec4F32,
    _in_angles: *mut f32,
    out_t: *mut FdVec3F32,
    out_q: *mut FdVec4F32,
    out_angles: *mut f32,
    summaries: *mut FdLocalOptSummaryF32,
    coords: *mut FdVec3F32,
    grads: *mut FdVec3F32,
    vecs: *mut f32,
    hessian: *mut f32,
    na: u32,
    nt: u32,
    np: u32,
    slots: u32,
    repulsion: *const f32,
    thresholds: *const f64,
    outcomes: *mut u32,
) {
    use cuda_device::thread;
    let base = thread::blockIdx_x() as usize * 4;
    if slots != 16 || base >= 16 || thread::blockDim_x() != 128 {
        return;
    }
    let lane = warp::lane_id();
    let level = warp::warp_id() as usize;
    let dst = base + level;
    let cfg = unsafe { *config };
    // chunk_steps encodes parity only in this entry. Endpoints 0 and 3
    // on odd rounds still take the unconditional block barrier.
    let odd = cfg.chunk_steps == 1;
    let src = base + if odd { 3 - level } else { level ^ 1 };
    let state = unsafe { *states.add(dst) };
    let peer = unsafe { *states.add(src) };
    let eligible = (!odd || level == 1 || level == 2)
        && state.initialized == 1
        && peer.initialized == 1
        && state.remaining_evals > 1
        && peer.remaining_evals > 1;
    if lane == 0 {
        unsafe { *outcomes.add(dst) = 0 };
    }
    if eligible {
        // src is a permutation: each warp has exclusive source-indexed
        // scratch. The objective is the DESTINATION's Hamiltonian.
        let correction =
            StericSlot::new(dst, repulsion, core::ptr::null_mut(), core::ptr::null_mut());
        if let Some((c, z, _, e)) = unsafe {
            opt_begin_group::<false, _>(
                correction,
                src,
                lane,
                grid,
                header,
                atoms,
                joints,
                moving,
                pairs,
                weights,
                cfg.opt,
                trans,
                quat,
                tors,
                out_t,
                out_q,
                out_angles,
                summaries,
                coords.add(src * na as usize),
                grads.add(src * na as usize),
                vecs,
                hessian,
                na,
                nt,
                np,
                // Steric exchange keeps the steric correction and atomic pairs.
                (),
                (),
            )
        } {
            let norm = unsafe { vec_norm_group::<false>(z.add(2 * c.dim as usize), c.dim, lane) };
            if lane == 0 {
                unsafe {
                    write_result(
                        &c,
                        src,
                        z,
                        e,
                        norm,
                        0,
                        1,
                        0,
                        FD_OPT_MAX_EVALUATIONS,
                        out_t,
                        out_q,
                        out_angles,
                        summaries,
                    )
                };
            }
        }
    }
    thread::sync_threads();
    if !eligible || dst > src || lane != 0 {
        return;
    }
    // Only the left owner commits this pair, and only after both cross
    // evaluations. An invalid destination still spends its reserved call.
    unsafe {
        let a = &mut *states.add(dst);
        let b = &mut *states.add(src);
        let x = *summaries.add(src);
        let y = *summaries.add(dst);
        a.total_evaluations += 1;
        b.total_evaluations += 1;
        a.remaining_evals -= 1;
        b.remaining_evals -= 1;
        let valid = |s: FdLocalOptSummaryF32| {
            s.status == FD_OPT_MAX_EVALUATIONS
                && s.evaluations == 1
                && s.total_energy.is_finite()
                && s.inter_energy.is_finite()
                && s.intra_energy.is_finite()
                && s.box_penalty.is_finite()
                && s.gradient_norm.is_finite()
                && s.max_box_violation <= cfg.feasibility_tolerance
        };
        let vx = valid(x);
        let vy = valid(y);
        if !vx || !vy {
            *outcomes.add(dst) = if vx { 2 } else { 1 };
            *outcomes.add(src) = if vy { 2 } else { 1 };
            return;
        }
        let delta = (x.total_energy as f64 - a.cur_total_energy as f64)
            + (y.total_energy as f64 - b.cur_total_energy as f64);
        let accept = *thresholds.add(dst) < -delta;
        *outcomes.add(dst) = if accept { 3 } else { 2 };
        *outcomes.add(src) = if accept { 3 } else { 2 };
        if accept {
            let install = |s: &mut FdMcChainStateF32, r: FdLocalOptSummaryF32| {
                s.cur_total_energy = r.total_energy;
                s.cur_inter_energy = r.inter_energy;
                s.cur_intra_energy = r.intra_energy;
                s.cur_box_penalty = r.box_penalty;
                s.cur_max_box_violation = r.max_box_violation;
                s.cur_grad_norm = r.gradient_norm;
            };
            install(a, x);
            install(b, y);
            core::ptr::swap(trans.add(dst), trans.add(src));
            core::ptr::swap(quat.add(dst), quat.add(src));
            for i in 0..nt as usize {
                core::ptr::swap(
                    tors.add(dst * nt as usize + i),
                    tors.add(src * nt as usize + i),
                );
            }
        }
    }
}
