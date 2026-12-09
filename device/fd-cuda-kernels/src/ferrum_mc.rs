//! Device-resident, independent opt00 chains followed by ordered candidate retention.

use core::{mem, slice};
use cuda_device::{kernel, thread};

use crate::abi::{
    FD_OPT_BEST_STATE_NOT_CONVERGED, FD_OPT_CONVERGED, FD_OPT_MAX_EVALUATIONS,
    FD_OPT_MAX_ITERATIONS, FdLocalOptAtomF32, FdLocalOptConfigF32, FdLocalOptSummaryF32,
    FdTorsionJointU32, FdVec3F32, FdVec4F32,
};
use crate::ferrum::{boxed_row, physical_row};
use crate::ferrum_abi::{INVALID_INITIAL, Neighbor, PoseConfig, Site};
use crate::ferrum_mc_abi::{BankReceipt, INIT_ATTEMPTS, NO_ROW, Receipt, SEARCH_THREADS, Settings};
use crate::ferrum_mc_bank::{BankConfig, CandidateRef, Emission, replay_bank};
use crate::ferrum_mc_control::{self as control, McIdentity, McMoves, McPose};
use crate::ferrum_mc_geometry::{FragmentGeometry, FragmentTransform, materialize};
use crate::local_opt::{group_any, run_s0_opt00_lane};

type Point = [f64; 3];

const _: () = {
    assert!(mem::size_of::<Site>() == 24 && mem::align_of::<Site>() <= 8);
    assert!(mem::size_of::<FdVec3F32>() == 16 && mem::align_of::<FdVec3F32>() <= 8);
    assert!(
        mem::size_of::<FragmentTransform>() <= 104 && mem::align_of::<FragmentTransform>() <= 8
    );
    assert!(mem::size_of::<CandidateRef>() <= 16 && mem::align_of::<CandidateRef>() <= 8);
    assert!(mem::size_of::<Emission>() <= 16 && mem::align_of::<Emission>() <= 8);
};

fn minus(a: Point, b: Point) -> Point {
    core::array::from_fn(|i| a[i] - b[i])
}

fn plus(a: Point, b: Point) -> Point {
    core::array::from_fn(|i| a[i] + b[i])
}

fn local(a: Point, origin: Point) -> [f32; 3] {
    minus(a, origin).map(|x| x as f32)
}

fn score_config(s: Settings, origin: Point) -> PoseConfig {
    PoseConfig {
        atoms: s.heavy,
        receptor_count: s.receptor,
        low: local(s.low, origin),
        high: local(s.high, origin),
        stiffness: s.stiffness,
    }
}

// Each of the 128 lanes owns a disjoint subset of the packed sites. The
// reduction supplies both a block-wide pack status and the consumer barrier.
unsafe fn pack_sites(
    templates: *const Site,
    coordinates: *const Point,
    count: usize,
    origin: Point,
    out: *mut Site,
) -> bool {
    let mut bad = false;
    for i in (thread::threadIdx_x() as usize..count).step_by(SEARCH_THREADS as usize) {
        unsafe {
            let position = local(*coordinates.add(i), origin);
            bad |= position.iter().any(|v| !v.is_finite());
            out.add(i).write(Site {
                position,
                ..*templates.add(i)
            });
        }
    }
    !group_any::<true>(bad)
}

fn valid_box(config: PoseConfig) -> bool {
    (0..3).all(|i| {
        config.low[i].is_finite() && config.high[i].is_finite() && config.low[i] < config.high[i]
    })
}

fn moves(s: Settings) -> McMoves {
    McMoves {
        translation_step: s.translation_step,
        rotation_step: s.rotation_step,
        torsion_step: s.torsion_step,
        probabilities: s.probabilities,
    }
}

fn eligible(status: u32) -> bool {
    matches!(
        status,
        FD_OPT_CONVERGED
            | FD_OPT_MAX_ITERATIONS
            | FD_OPT_MAX_EVALUATIONS
            | FD_OPT_BEST_STATE_NOT_CONVERGED
    )
}

unsafe fn replay_values(
    config: PoseConfig,
    receptor: *const Site,
    ligand: *const Site,
    offsets: *const u32,
    neighbors: *const Neighbor,
    row: *mut Receipt,
) {
    let leader = thread::threadIdx_x() == 0;
    if leader {
        unsafe {
            (*row).replay_evaluations = 1;
        }
    }
    for i in 0..config.atoms as usize {
        let physical = unsafe {
            physical_row::<false>(
                receptor,
                ligand,
                offsets,
                neighbors,
                config.receptor_count,
                i,
                i,
            )
        };
        if leader {
            unsafe {
                let scored = boxed_row::<false>(physical, config, (*ligand.add(i)).position);
                if physical.status != 0
                    || !scored.penalty.is_finite()
                    || physical.terms.iter().any(|x| !x.is_finite())
                {
                    (*row).error = 4;
                }
                (*row).penalty += f64::from(scored.penalty);
                for k in 0..5 {
                    (*row).terms[k] += f64::from(physical.terms[k]);
                }
            }
        }
    }
}

/// # Safety
/// Launch one 128-thread CTA per chain with immutable, validated S0 topology,
/// chart, receptor world positions and settings. Each chain owns a disjoint
/// layout.chain_words scratch span. Reserve and zero all row-major outputs,
/// including every skipped slot, before dispatch. Keep all spans through the
/// subsequent bank launch and transfer completion.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_ferrum_s0_mc_search_f32(
    settings: *const Settings,
    options: *const FdLocalOptConfigF32,
    receptor_template: *const Site,
    receptor_xyz: *const Point,
    ligand_template: *const Site,
    heavy: *const u32,
    offsets: *const u32,
    neighbors: *const Neighbor,
    atoms: *const FdLocalOptAtomF32,
    joints: *const FdTorsionJointU32,
    moving: *const u32,
    reference: *const Point,
    axes: *const [u32; 2],
    enclosing: *const u32,
    owners: *const u32,
    scratch: *mut u64,
    receipts: *mut Receipt,
    torsions: *mut f64,
    heavy_xyz: *mut Point,
) {
    let s = unsafe { *settings };
    let Some(layout) = s.layout() else {
        return;
    };
    let chain = thread::blockIdx_x() as usize;
    let chains = s.chains as usize;
    if chain >= chains {
        return;
    }
    let leader = thread::threadIdx_x() == 0;
    if thread::blockDim_x() != SEARCH_THREADS {
        if leader {
            unsafe {
                (*receipts.add(chain)).error = 1;
            }
        }
        return;
    }

    let nt = s.torsions as usize;
    let na = s.atoms as usize;
    let nh = s.heavy as usize;
    let identity = McIdentity {
        seed: s.seed,
        ligand_identity_hash: s.ligand_identity_hash,
        chain: chain as u64,
    };
    let dimensions = [s.atoms, s.torsions, s.hessian];
    unsafe {
        let base = scratch.add(chain * layout.chain_words);
        let receptor = base.add(layout.receptor).cast::<Site>();
        let ligand = base.add(layout.ligand).cast::<Site>();
        let input_angles = base.add(layout.base_angles).cast::<f32>();
        let output_angles = base.add(layout.out_angles).cast::<f32>();
        let frames = base.add(layout.frames).cast::<FragmentTransform>();
        let world = base.add(layout.world).cast::<Point>();
        let first = *reference.add(*heavy as usize);
        let mut walker = NO_ROW;
        for round in 0..(INIT_ATTEMPTS + s.steps as usize) {
            let initializing = round < INIT_ATTEMPTS;
            if initializing != (walker == NO_ROW) {
                continue;
            }

            let step = (round + 1).saturating_sub(INIT_ATTEMPTS) as u64;
            let slot = round * chains + chain;
            let row = receipts.add(slot);
            let angles = torsions.add(slot * nt);
            let emitted = heavy_xyz.add(slot * nh);
            if leader {
                row.write(Receipt {
                    attempted: 1,
                    ..Default::default()
                });
                let trial_angles = slice::from_raw_parts_mut(angles, nt);
                let pose = if initializing {
                    control::initial_pose(identity, round as u64, s.low, s.high, trial_angles)
                } else {
                    let prev = &*receipts.add(walker as usize);
                    trial_angles.copy_from_slice(slice::from_raw_parts(
                        torsions.add(walker as usize * nt),
                        nt,
                    ));
                    control::propose(
                        identity,
                        step,
                        McPose {
                            translation: plus(prev.translation, s.pivot),
                            rotation: prev.rotation,
                        },
                        trial_angles,
                        moves(s),
                    )
                };
                (*row).translation = minus(pose.translation, s.pivot);
                (*row).rotation = pose.rotation;
                for (i, &angle) in trial_angles.iter().enumerate() {
                    input_angles
                        .add(i)
                        .write(control::wrap_angle_pi(angle) as f32);
                }
            }
            thread::sync_threads();
            let displacement = (*row).translation;
            let origin = plus(first, displacement);
            let config = score_config(s, origin);
            let packed = pack_sites(
                receptor_template,
                receptor_xyz,
                s.receptor as usize,
                origin,
                receptor,
            );
            if !packed || !valid_box(config) {
                if leader {
                    (*row).error = 2;
                }
                return;
            }
            if leader {
                let [w, x, y, z] = (*row).rotation.map(|v| v as f32);
                let mut out_t = FdVec3F32::default();
                let mut out_q = FdVec4F32::default();
                let mut summary = FdLocalOptSummaryF32::default();
                run_s0_opt00_lane(
                    receptor,
                    ligand_template,
                    heavy,
                    offsets,
                    neighbors,
                    &config,
                    atoms,
                    joints,
                    moving,
                    options,
                    &FdVec3F32::default(),
                    &FdVec4F32 { w, x, y, z },
                    input_angles,
                    &mut out_t,
                    &mut out_q,
                    output_angles,
                    &mut summary,
                    base.add(layout.coords).cast(),
                    base.add(layout.gradients).cast(),
                    base.add(layout.vectors).cast(),
                    base.add(layout.hessian).cast(),
                    dimensions.as_ptr(),
                );
                (*row).termination = summary.status;
                (*row).iterations = summary.iterations;
                (*row).evaluations = summary.evaluations;
                (*row).line_search_steps = summary.line_search_steps;
                (*row).gradient_norm = summary.gradient_norm;
                if summary.status != INVALID_INITIAL {
                    let displacement =
                        plus(displacement, [out_t.x, out_t.y, out_t.z].map(f64::from));
                    let rotation =
                        control::normalize([out_q.w, out_q.x, out_q.y, out_q.z].map(f64::from));
                    (*row).translation = displacement;
                    (*row).rotation = rotation;
                    for i in 0..nt {
                        angles.add(i).write(f64::from(*output_angles.add(i)));
                    }
                    for i in 0..=nt {
                        frames.add(i).write(FragmentTransform::IDENTITY);
                    }
                    let geometry = FragmentGeometry {
                        reference: slice::from_raw_parts(reference, na),
                        pivot: s.pivot,
                        axes: slice::from_raw_parts(axes, nt),
                        enclosing: slice::from_raw_parts(enclosing, nt),
                        owners: slice::from_raw_parts(owners, na),
                    };
                    if summary.status > FD_OPT_BEST_STATE_NOT_CONVERGED
                        || !materialize(
                            geometry,
                            displacement,
                            rotation,
                            slice::from_raw_parts(angles, nt),
                            slice::from_raw_parts_mut(frames, nt + 1),
                            slice::from_raw_parts_mut(world, na),
                        )
                    {
                        (*row).error = 3;
                    } else {
                        let mut violation = 0.0_f64;
                        for i in 0..nh {
                            let coord = *world.add(*heavy.add(i) as usize);
                            emitted.add(i).write(coord);
                            let [x, y, z] = core::array::from_fn(|k| {
                                coord[k] - coord[k].max(s.low[k]).min(s.high[k])
                            });
                            violation =
                                violation.max(control::math::hypot(control::math::hypot(x, y), z));
                        }
                        (*row).violation = violation;
                    }
                }
            }
            thread::sync_threads();
            if (*row).error != 0 {
                return;
            }
            if (*row).termination == INVALID_INITIAL {
                continue;
            }
            let replay_origin = *emitted;
            let config = score_config(s, replay_origin);
            let packed_r = pack_sites(
                receptor_template,
                receptor_xyz,
                s.receptor as usize,
                replay_origin,
                receptor,
            );
            let packed_l = pack_sites(ligand_template, emitted, nh, replay_origin, ligand);
            if !packed_r || !packed_l || !valid_box(config) {
                if leader {
                    (*row).error = 2;
                }
                return;
            }
            replay_values(config, receptor, ligand, offsets, neighbors, row);
            if leader {
                let [a, b, c, d, e] = (*row).terms;
                let objective = a + b + c + d + e + (*row).penalty;
                (*row).objective = objective;
                if !objective.is_finite() {
                    (*row).error = 4;
                }
                if (*row).error == 0 && eligible((*row).termination) {
                    (*row).eligible = 1;
                    (*row).feasible = u32::from((*row).violation <= s.feasibility_tolerance);
                    let accepted = initializing
                        || control::metropolis(
                            identity,
                            step,
                            objective - (*receipts.add(walker as usize)).objective,
                            s.temperature,
                        );
                    (*row).accepted = u32::from(accepted);
                }
            }
            thread::sync_threads();
            if (*row).error != 0 {
                return;
            }
            if (*row).accepted == 1 {
                walker = slot as u64;
            }
        }
    }
}

/// # Safety
/// Enqueue one thread after the completed search on the owning stream. Reserve
/// layout.bank_words scratch, one ID per receipt and one output index per mode.
/// An error invalidates the entire task, including partially filled output.
#[kernel]
pub unsafe fn fd_ferrum_s0_mc_bank_f64(
    settings: *const Settings,
    receipts: *const Receipt,
    heavy_xyz: *const Point,
    scratch: *mut u64,
    ids: *mut u64,
    selected: *mut u64,
    result: *mut BankReceipt,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        result.write(BankReceipt {
            status: 1,
            length: 0,
            best: NO_ROW,
        });
        let s = *settings;
        let Some(layout) = s.layout() else {
            return;
        };
        let config = BankConfig {
            chains: s.chains as usize,
            init_attempts: INIT_ATTEMPTS,
            proposals_per_chain: s.steps as usize,
            heavy_atoms: s.heavy as usize,
            modes: s.modes as usize,
        };
        let emissions = scratch.add(layout.emissions).cast::<Emission>();
        for i in 0..layout.rows {
            let row = &*receipts.add(i);
            if row.error != 0 {
                (*result).status = 2;
                return;
            }
            emissions.add(i).write(Emission {
                objective: row.objective,
                attempted: row.attempted == 1,
                eligible: row.eligible == 1,
                feasible: row.feasible == 1,
            });
        }
        let pool = slice::from_raw_parts_mut(scratch.add(layout.pool).cast(), layout.pool_count);
        let ranked =
            slice::from_raw_parts_mut(scratch.add(layout.ranked).cast(), layout.ranked_count);
        let output =
            slice::from_raw_parts_mut(scratch.add(layout.output).cast(), layout.output_count);
        let Ok(bank) = replay_bank(
            config,
            slice::from_raw_parts(emissions, layout.rows),
            slice::from_raw_parts(heavy_xyz, layout.emitted_coords),
            slice::from_raw_parts_mut(ids, layout.rows),
            pool,
            ranked,
            output,
        ) else {
            (*result).status = 3;
            return;
        };
        for (i, entry) in output[..bank.output_len].iter().enumerate() {
            selected.add(i).write(entry.receipt_index as u64);
        }
        result.write(BankReceipt {
            status: 0,
            length: bank.output_len as u32,
            best: bank.best.map_or(NO_ROW, |entry| entry.receipt_index as u64),
        });
    }
}
