//! Device-resident exploration only. Promotion, bank and output admission are separate.

use super::*;
use crate::{grid::GridProjection, FdGridHeaderF32, GpuStericGrid};

pub(crate) mod exchange;
pub(crate) mod observation;
pub(crate) mod restart;

const SLOTS: usize = 16;
pub(super) const MAX_ATTEMPTS: u32 = 5;

/// A single bounded, opt-in Vina opt00 exploration interval. Chain IDs index
/// the fixed schedule and cannot be reordered between chunk launches.
/// No soft state is eligible for publication without a separate hard solve.
pub struct GpuStericEpoch<'a> {
    workspace: GpuMcWorkspace,
    hard: &'a GpuReceptorGrid,
    options: McChunkOptions,
    quotas: [u32; SLOTS],
    suffix: bool,
    initial_upload_ms: f64,
    last_states: [FdMcChainStateF32; SLOTS],
}

fn validate_epoch(
    h: FdGridHeaderF32,
    projection: GridProjection,
    quotas: &[u32; SLOTS],
) -> Result<(), CudaError> {
    if quotas.contains(&u32::MAX) {
        return Err(CudaError::InvalidInput(
            "steric MC needs finite slot quotas",
        ));
    }
    // A minimizer may cross any face. A partial last cell is safe only if
    // both grids project coordinates and derivatives to the same box.
    crate::grid::validate_header(0, h)?;
    if projection == GridProjection::SearchBox {
        return Ok(());
    }
    for (origin, nodes, lo, hi) in [
        (h.origin_x, h.nx, h.box_min_x, h.box_max_x),
        (h.origin_y, h.ny, h.box_min_y, h.box_max_y),
        (h.origin_z, h.nz, h.box_min_z, h.box_max_z),
    ] {
        if nodes < 2 || origin != lo || h.spacing.mul_add((nodes - 1) as f32, origin) != hi {
            return Err(CudaError::InvalidInput(
                "steric MC needs a box-aligned grid",
            ));
        }
    }
    Ok(())
}

impl<'a> GpuStericEpoch<'a> {
    /// Fixed v1 Hamiltonian for a particular active slot.
    pub fn lambda(slot: usize) -> Option<f32> {
        (slot < SLOTS).then(|| [1.0, 0.8, 0.6, 0.4][slot % 4])
    }

    /// Allocate one 16-chain workspace and copy the supplied starts once.
    /// Per-slot quotas include initialization and every attempted local solve.
    /// The caller owns the epoch split and must reserve promotion work first.
    pub fn new(
        grids: &'a GpuStericGrid,
        ligand: &LocalOptLigandDesc,
        seed: u64,
        identity: u64,
        starts: &[LocalOptPoseF32; SLOTS],
        quotas: [u32; SLOTS],
        local_opt: LocalOptOptions,
    ) -> Result<Self, CudaError> {
        let hard = grids.reference();
        validate_epoch(hard.grid_header(), hard.projection, &quotas)?;
        let options = McChunkOptions {
            local_opt,
            ..McChunkOptions::default()
        };
        options.validate()?;
        let correction = grids.checked_repulsion()?.buffer_lease();
        let mut workspace = GpuMcWorkspace::with_warp_policy(
            hard,
            ligand,
            CudaScoringProfile::Vina.default_weights(),
            SLOTS,
            McWarpPolicy::Fixed(McChunkMode::Steric),
        )?;
        workspace
            .cuda
            .as_mut()
            .ok_or(CudaError::DriverLibraryUnavailable)?
            .repulsion = Some(correction);
        let specs: [_; SLOTS] = std::array::from_fn(|slot| ChainInitSpec {
            seed,
            ligand_identity_hash: identity,
            logical_chain_id: slot,
            eval_budget: Some(quotas[slot]),
        });
        let initial_upload_ms = workspace.init_chains_with_specs(starts, &specs)?;
        Ok(Self {
            workspace,
            hard,
            options,
            quotas,
            suffix: false,
            initial_upload_ms,
            last_states: [FdMcChainStateF32::default(); SLOTS],
        })
    }

    /// Include the first pose in the attempt count. The unchanged generic
    /// MC default is four. Cooperative v1 may make four additional retries.
    pub fn with_initial_attempts(self, attempts: u32) -> Result<Self, CudaError> {
        let tolerance = self.options.feasibility_tolerance;
        self.with_search_limits(attempts, tolerance)
    }

    /// Bind the host's resolved box feasibility contract before the first
    /// solve. Both admission and subsequent restart validation use it.
    /// Reserve the capture bytes with observation_bytes_with_attempts.
    pub fn with_search_limits(mut self, attempts: u32, tolerance: f32) -> Result<Self, CudaError> {
        if self.workspace.launch_generation != 0 || self.workspace.poisoned {
            return Err(CudaError::InvalidInput(
                "steric initialization has already started",
            ));
        }
        self.options.max_init_attempts = attempts;
        self.options.feasibility_tolerance = tolerance;
        self.options.validate_attempts(MAX_ATTEMPTS)?;
        Ok(self)
    }

    /// Elapsed CPU time for the initial synchronous state copies only.
    pub fn initial_upload_ms(&self) -> f64 {
        self.initial_upload_ms
    }

    /// Run up to `steps` proposals per slot. Zero performs initialization only.
    /// Counts are cumulative. `best_feasible_chain` compares hard slots only;
    /// each other energy belongs exclusively to its slot's Hamiltonian.
    pub fn advance(&mut self, steps: u32) -> Result<McChunkResult, CudaError> {
        if self.workspace.active_chains != SLOTS {
            return Err(CudaError::InvalidInput("steric MC requires all 16 slots"));
        }
        let result = self.workspace.run_chunk(
            self.hard,
            McChunkOptions {
                chunk_steps: steps,
                ..self.options
            },
        )?;
        if result.chains.len() != SLOTS
            || result.chains.iter().zip(self.quotas).any(|(c, q)| {
                c.state
                    .total_evaluations
                    .checked_add(c.state.remaining_evals)
                    != Some(q)
            })
        {
            self.workspace.poisoned = true;
            return Err(CudaError::InvalidInput(
                "steric MC slot accounting mismatch",
            ));
        }
        for (previous, chain) in self.last_states.iter_mut().zip(&result.chains) {
            *previous = chain.state;
        }
        Ok(result)
    }
}

#[cfg(test)]
fn checked_interval(
    epoch: &mut GpuStericEpoch<'_>,
    steps: u32,
    first_capture: bool,
) -> observation::StericInterval {
    use crate::driver::copy_trace::{take, take_activity, Activity, CopyTrace};
    let torsions = epoch.workspace.num_torsions as usize;
    let attempts = epoch.options.max_init_attempts;
    let _ = take();
    let _ = take_activity();
    let interval = epoch.advance_observed(steps).unwrap();
    let observed = take();
    let activity = take_activity();
    let mut expected = Activity {
        launches: 1,
        // The final stream wait covers the snapshot marker and all DMA.
        event_syncs: 0,
        stream_syncs: 1,
        ..Default::default()
    };
    if first_capture {
        expected.device_allocations = 2;
        expected.device_bytes =
            GpuStericEpoch::observation_bytes_with_attempts(torsions, attempts).unwrap();
    }
    assert_eq!(activity, expected);
    let base = interval.snapshot.successful_buffer_traffic().unwrap();
    assert_eq!(
        observed,
        CopyTrace {
            async_htod_bytes: base.htod_bytes,
            async_htod_copies: base.htod_copies,
            async_dtoh_bytes: base.dtoh_bytes,
            async_dtoh_copies: base.dtoh_copies,
            sync_dtoh_bytes: interval.observation_bytes as u64,
            sync_dtoh_copies: interval.observation_copies,
            ..Default::default()
        }
    );
    let solves = interval.observations.len();
    let rows = (steps + attempts) as usize * SLOTS;
    eprintln!(
        "steric interval steps={steps} torsions={torsions} solves={solves}/{rows} {observed:?} {activity:?}"
    );
    interval
}

#[cfg(test)]
pub(super) fn check_device(
    session: &crate::CudaSession,
    header: FdGridHeaderF32,
    ligand: &LocalOptLigandDesc,
    pose: &LocalOptPoseF32,
) {
    let profile = CudaScoringProfile::Vina;
    let site = profile.xs_site(0, [1.0, 1.0, 1.0]).unwrap();
    let (grids, _) = GpuStericGrid::build(session, header, &[site]).unwrap();
    let starts = std::array::from_fn(|_| LocalOptPoseF32 {
        translation: [0.7, 0.6, 0.9],
        ..pose.clone()
    });
    let at = ligand.atoms[0];
    let gt = crate::FdLigandAtomTemplateF32 {
        radius: at.radius,
        flags: at.flags,
        type_id: at.type_id,
        _pad: 0,
    };
    let xyz = FdVec3F32 {
        x: 0.7,
        y: 0.6,
        z: 0.9,
        _pad: 0.0,
    };
    let independent = grids
        .evaluate(&[gt], &[], &[xyz; 4], &[1.0, 0.8, 0.6, 0.4])
        .unwrap();
    let mut one = GpuStericEpoch::new(
        &grids,
        ligand,
        42,
        17,
        &starts,
        [1; SLOTS],
        LocalOptOptions::default(),
    )
    .unwrap();
    let first = one.advance(0).unwrap();
    assert_eq!(
        one.exchange(false, [0.5; SLOTS]).unwrap().attempted_pairs,
        0
    );
    let varied = std::array::from_fn(|i| LocalOptPoseF32 {
        translation: [0.7 - 0.05 * (i % 4) as f32, 0.6, 0.9],
        ..pose.clone()
    });
    let mut re = GpuStericEpoch::new(
        &grids,
        ligand,
        42,
        17,
        &varied,
        [12; SLOTS],
        LocalOptOptions {
            max_evaluations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let before = re.advance(0).unwrap();
    assert!(re.exchange(false, [1.; SLOTS]).is_err());
    let x = re.exchange(false, [1e-100; SLOTS]).unwrap();
    assert_eq!(
        (x.attempted_pairs, x.accepted_pairs, x.invalid_destinations),
        (8, 8, 0)
    );
    for (i, chain) in x.snapshot.chains.iter().enumerate() {
        assert_eq!(chain.cur_pose, before.chains[i ^ 1].cur_pose);
        assert_eq!(chain.best_pose, before.chains[i].best_pose);
        let [x, y, z] = chain.cur_pose.translation;
        let direct = grids
            .evaluate(
                &[gt],
                &[],
                &[FdVec3F32 { x, y, z, _pad: 0. }],
                &[GpuStericEpoch::lambda(i).unwrap()],
            )
            .unwrap();
        assert!((chain.state.cur_total_energy - direct.outputs[0].total_energy).abs() < 1e-5);
    }
    let y = re.exchange(true, [1e-100; SLOTS]).unwrap();
    assert_eq!((y.attempted_pairs, y.accepted_pairs), (4, 4));
    assert_eq!(y.snapshot.total_evaluations, 40);
    re.advance_observed(1).unwrap();
    // Infeasible source at slot 0 invalidates only one destination;
    // both calls are charged. Slot 2 has only the protected last call.
    let mut outside = varied.clone();
    outside[0].translation[0] = -0.2;
    let mut budgets = [12; SLOTS];
    budgets[2] = 2;
    let mut gated = GpuStericEpoch::new(
        &grids,
        ligand,
        42,
        17,
        &outside,
        budgets,
        LocalOptOptions {
            max_evaluations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let prior = gated.advance(0).unwrap();
    let mixed = gated.exchange(false, [0.5; SLOTS]).unwrap();
    assert_eq!((mixed.attempted_pairs, mixed.invalid_destinations), (7, 1));
    assert_eq!(mixed.snapshot.total_evaluations, 30);
    for i in 0..4 {
        let c = &mixed.snapshot.chains[i];
        assert_eq!(c.cur_pose, prior.chains[i].cur_pose);
        assert_eq!(c.state.total_evaluations, if i < 2 { 2 } else { 1 });
    }
    assert_eq!(first.total_evaluations, 16);
    assert_eq!(first.best_feasible_chain, Some(0));
    for (i, c) in first.chains.iter().enumerate() {
        let obs = c.state;
        assert_eq!((obs.initialized, obs.remaining_evals), (1, 0));
        let expected = independent.outputs[i % 4];
        assert_eq!(expected.status, 0);
        assert!((obs.cur_total_energy - expected.total_energy).abs() < 1e-5);
        assert_eq!(obs.cur_box_penalty, expected.box_penalty);
        assert_eq!(obs.cur_intra_energy, expected.intra_energy);
        if i % 4 != 0 {
            assert!(obs.cur_total_energy < first.chains[i - 1].state.cur_total_energy);
        }
    }

    let local = LocalOptOptions {
        max_evaluations: 16,
        ..LocalOptOptions::default()
    };
    let quotas = std::array::from_fn(|i| if i == 15 { 0 } else { 82 + i as u32 });
    let build = || GpuStericEpoch::new(&grids, ligand, 42, 17, &starts, quotas, local).unwrap();
    let mut split = build();
    split.workspace.active_chains -= 1;
    assert!(matches!(
        split.advance(1),
        Err(CudaError::InvalidInput("steric MC requires all 16 slots"))
    ));
    assert_eq!(split.workspace.launch_generation, 0);
    split.workspace.active_chains = SLOTS;
    let mid = split.advance(2).unwrap();
    let end = split.advance(3).unwrap();
    let full = build().advance(5).unwrap();
    use crate::driver::copy_trace::{take_activity, Activity};
    let _ = take_activity();
    let mut observed = build();
    let setup = take_activity();
    assert!(setup.device_allocations > 0 && setup.device_bytes > 0);
    assert!(setup.pinned_allocations > 0 && setup.pinned_bytes > 0);
    assert_eq!(setup.launches, 0);
    eprintln!("steric epoch setup {setup:?}");
    assert!(observed.advance_observed(65).is_err());
    assert_eq!(take_activity(), Activity::default());
    let early = checked_interval(&mut observed, 2, true);
    let late = checked_interval(&mut observed, 3, false);
    assert_eq!(early.snapshot.chains, mid.chains);
    assert_eq!(late.snapshot.chains, full.chains);
    assert_eq!(late.snapshot.best_feasible_chain, full.best_feasible_chain);
    assert_eq!(early.observation_bytes, 6 * 16 * 88);
    assert_eq!(late.observation_bytes, 7 * 16 * 88);
    assert_eq!(late.observation_copies, 1);
    assert!(early.observation_read_ms.is_finite());
    let events: Vec<_> = early
        .observations
        .iter()
        .chain(&late.observations)
        .collect();
    assert_eq!(
        events
            .iter()
            .map(|s| u64::from(s.summary.evaluations))
            .sum::<u64>(),
        full.total_evaluations
    );
    assert!(events.iter().all(|s| s.slot < 15));
    assert!(late.observations.iter().all(|s| s.initialization.is_none()));
    let rejected = events
        .iter()
        .filter(|s| !s.accepted && s.pose.is_some())
        .count();
    assert_eq!(
        rejected,
        full.chains
            .iter()
            .map(|c| c.state.proposals_rejected_mc as usize)
            .sum::<usize>()
    );
    let idle = observed.advance_observed(0).unwrap();
    assert!(idle.observations.is_empty());
    assert_eq!(idle.snapshot.chains, full.chains);
    eprintln!(
        "steric observations: {} solves, {rejected} rejected poses, {} bytes, {:.3} ms extra reads",
        events.len(),
        early.observation_bytes + late.observation_bytes,
        early.observation_read_ms + late.observation_read_ms
    );
    // A one-evaluation solve cannot optimize away unfavorable moves. Trace
    // actual Metropolis rejections and rescore the recorded trial coordinates.
    let cost_one = LocalOptOptions {
        max_evaluations: 1,
        ..local
    };
    let make_short =
        || GpuStericEpoch::new(&grids, ligand, 42, 17, &starts, [65; SLOTS], cost_one).unwrap();
    let mut trace = make_short();
    let chunk = trace.advance_observed(64).unwrap();
    let plain = make_short().advance(64).unwrap();
    assert_eq!(chunk.snapshot.chains, plain.chains);
    assert_eq!(chunk.snapshot.total_evaluations, 65 * 16);
    assert_eq!(chunk.observations.len(), 65 * 16);
    let rejected: Vec<_> = chunk
        .observations
        .iter()
        .filter(|row| !row.accepted && row.pose.is_some())
        .collect();
    assert!(!rejected.is_empty());
    let coords: Vec<_> = rejected
        .iter()
        .map(|row| {
            let [x, y, z] = row.pose.as_ref().unwrap().translation;
            FdVec3F32 { x, y, z, _pad: 0. }
        })
        .collect();
    let scales: Vec<_> = rejected
        .iter()
        .map(|v| GpuStericEpoch::lambda(v.slot).unwrap())
        .collect();
    let scored = grids.evaluate(&[gt], &[], &coords, &scales).unwrap();
    assert_eq!(scored.outputs.len(), rejected.len());
    for (row, output) in rejected.iter().zip(scored.outputs) {
        assert_eq!(output.status, 0);
        assert_eq!(output.inter_energy, row.summary.inter_energy);
        assert_eq!(output.box_penalty, row.summary.box_penalty);
    }
    eprintln!(
        "steric compact trial verification: {} rejected poses in {} solves",
        rejected.len(),
        chunk.observations.len()
    );
    assert!(trace.advance_observed(1).unwrap().observations.is_empty());
    // Exercise a real boundary with independent slot quotas, one failed
    // fresh attempt and a slot which has never initialized.
    let mut varied = starts.clone();
    varied[8].translation[0] = 0.9;
    let mut prefix = [1; SLOTS];
    prefix[15] = 0;
    let new = || GpuStericEpoch::new(&grids, ligand, 42, 17, &varied, prefix, cost_one).unwrap();
    assert!(new().with_initial_attempts(6).is_err());
    assert!(new().with_search_limits(5, f32::NAN).is_err());
    assert!(new().with_search_limits(5, -0.001).is_err());
    let mut resumed = new().with_initial_attempts(5).unwrap();
    let mut suffix = std::array::from_fn(|slot| {
        if slot == 15 || slot == 4 {
            0
        } else {
            2 + slot as u32 % 3
        }
    });
    assert!(resumed.begin_suffix(suffix, &[]).is_err());
    let init = resumed.advance_observed(0).unwrap();
    assert_eq!(init.observation_bytes, 5 * SLOTS * 88);
    assert_eq!(init.snapshot.total_evaluations, 15);
    let prior = &init.snapshot.chains;
    let donor = &prior[8];
    assert_ne!(donor.cur_pose, prior[0].cur_pose);
    let state = donor.state;
    let minimum = restart::StericHardMinimum {
        pose: donor.cur_pose.clone(),
        inter_energy: state.cur_inter_energy,
        intra_energy: state.cur_intra_energy,
        box_penalty: state.cur_box_penalty,
        total_energy: state.cur_total_energy,
        max_box_violation: state.cur_max_box_violation,
        gradient_norm: state.cur_grad_norm,
    };
    let changes = [0, 4, 8, 12].map(|slot| restart::StericRestart {
        slot,
        proposal_index: u32::from(slot < 8),
        minimum: (slot != 4).then(|| minimum.clone()),
    });
    suffix[15] = 1;
    assert!(resumed.begin_suffix(suffix, &changes).is_err());
    suffix[15] = 0;
    let mut bad = changes.clone();
    bad[3].minimum.as_mut().unwrap().gradient_norm = f32::INFINITY;
    assert!(resumed.begin_suffix(suffix, &bad).is_err());
    assert_eq!(&resumed.advance(0).unwrap().chains, prior);
    let _ = crate::driver::copy_trace::take();
    let _ = take_activity();
    let traffic = resumed.begin_suffix(suffix, &changes).unwrap();
    let activity = take_activity();
    assert_eq!(
        activity,
        Activity {
            stream_syncs: 1,
            ..Default::default()
        }
    );
    eprintln!("steric restart {activity:?}");
    assert_eq!(
        crate::driver::copy_trace::take(),
        crate::driver::copy_trace::CopyTrace {
            sync_htod_bytes: traffic.bytes as u64,
            sync_htod_copies: traffic.copies,
            ..Default::default()
        }
    );
    assert_eq!(traffic.copies, 7);
    assert_eq!(
        traffic.bytes,
        std::mem::size_of_val(&resumed.last_states) + 3 * 32
    );
    assert!(traffic.upload_ms.is_finite());
    assert!(resumed.begin_suffix(suffix, &changes).is_err());
    let idle = resumed.advance_observed(0).unwrap();
    assert!(idle.observations.is_empty());
    for (slot, (before, after)) in prior.iter().zip(&idle.snapshot.chains).enumerate() {
        assert_eq!(before.best_pose, after.best_pose);
        let mut expected = before.state;
        expected.remaining_evals = suffix[slot];
        expected.budget_exhausted = u32::from(suffix[slot] == 0);
        if matches!(slot, 0 | 4) {
            expected.proposal_index += 1;
        }
        if matches!(slot, 0 | 8 | 12) {
            assert_eq!(after.cur_pose, minimum.pose);
            expected.cur_total_energy = minimum.total_energy;
            expected.cur_inter_energy = minimum.inter_energy;
            expected.cur_grad_norm = minimum.gradient_norm;
        } else {
            assert_eq!(before.cur_pose, after.cur_pose);
        }
        assert_eq!(after.state, expected, "checkpoint slot {slot}");
    }
    let first = resumed.advance_observed(1).unwrap();
    let last = resumed.advance_observed(3).unwrap();
    assert_eq!(
        first.observations.len() + last.observations.len(),
        suffix.iter().sum::<u32>() as usize
    );
    assert_eq!(
        last.snapshot.total_evaluations,
        15 + u64::from(suffix.iter().sum::<u32>())
    );
    let mut replay = new().with_initial_attempts(5).unwrap();
    replay.advance(0).unwrap();
    replay.begin_suffix(suffix, &changes).unwrap();
    let one_chunk = replay.advance(4).unwrap();
    assert_eq!(one_chunk.chains, last.snapshot.chains);
    assert!(replay.with_initial_attempts(3).is_err());

    // Same population, no new initialization or recycled failed-slot work.
    // A one-evaluation solve makes the boundaries exact proposal boundaries.
    let extra: [u32; SLOTS] = std::array::from_fn(|i| u32::from(i != 15));
    let ceilings = std::array::from_fn(|i| prefix[i] + suffix[i] + 2 * extra[i]);
    let mut reference = new().with_initial_attempts(5).unwrap();
    assert!(reference.extend_population(extra, &[], &ceilings).is_err());
    reference.advance(0).unwrap();
    let whole = std::array::from_fn(|i| suffix[i] + 2 * extra[i]);
    reference.begin_suffix(whole, &changes).unwrap();
    let expected = reference.advance(6).unwrap();
    for round in 1..=2 {
        let traffic = resumed.extend_population(extra, &[], &ceilings).unwrap();
        assert_eq!(traffic.copies, 1);
        assert!(resumed.extend_population(extra, &[], &ceilings).is_err());
        let observed = resumed.advance_observed(1).unwrap();
        assert_eq!(observed.observations.len(), 15);
        assert!(observed
            .observations
            .iter()
            .all(|r| r.initialization.is_none()));
        assert_eq!(
            observed.snapshot.total_evaluations,
            last.snapshot.total_evaluations + round * 15
        );
        if round == 2 {
            assert_eq!(observed.snapshot.chains, expected.chains);
        }
    }
    assert!(resumed.extend_population(extra, &[], &ceilings).is_err());
    assert!(resumed.begin_suffix(extra, &changes).is_err());

    // Separate donation control: replace only a hard walker after the drain.
    let limits = std::array::from_fn(|i| ceilings[i] + extra[i]);
    let slot = 8;
    let mut update = restart::StericRestart {
        slot,
        proposal_index: expected.chains[slot].state.proposal_index,
        minimum: Some(minimum.clone()),
    };
    update.proposal_index += 1;
    assert!(resumed
        .extend_population(extra, std::slice::from_ref(&update), &limits)
        .is_err());
    update.proposal_index -= 1;
    resumed
        .extend_population(extra, &[update], &limits)
        .unwrap();
    let pending = resumed.advance(0).unwrap();
    for (i, chain) in pending.chains.iter().enumerate() {
        let prev = &expected.chains[i];
        assert_eq!(chain.state.rng_state, prev.state.rng_state);
        assert_eq!(chain.state.proposal_index, prev.state.proposal_index);
        assert_eq!(chain.state.total_evaluations, prev.state.total_evaluations);
        assert_eq!(chain.best_pose, prev.best_pose);
        assert_eq!(
            &chain.cur_pose,
            if i == slot {
                &minimum.pose
            } else {
                &prev.cur_pose
            }
        );
    }
    assert_eq!(
        resumed.advance(1).unwrap().total_evaluations,
        expected.total_evaluations + 15
    );
    eprintln!(
        "steric checkpoint: {traffic:?}, {} device evaluations",
        one_chunk.total_evaluations
    );
    assert_eq!(end.chains, full.chains);
    assert_eq!(end.best_feasible_chain, full.best_feasible_chain);
    // The resident ABI marks exhausted initialization as terminal (2).
    for snapshot in [&mid, &end, &full] {
        let empty = snapshot.chains[15].state;
        assert_eq!(empty.initialized, 2);
        assert_eq!(empty.budget_exhausted, 1);
        assert_eq!(empty.remaining_evals, 0);
        assert_eq!(empty.total_evaluations, 0);
        assert_eq!(empty.proposals_attempted, 0);
        assert_eq!(empty.has_best, 0);
        assert_eq!(snapshot.chains[15].cur_pose, starts[15]);
        assert_eq!(snapshot.chains[15].best_pose, starts[15]);
    }
    assert!(end.total_evaluations > mid.total_evaluations);
    let mut baseline = GpuMcWorkspace::with_warp_policy(
        grids.reference(),
        ligand,
        profile.default_weights(),
        SLOTS,
        McWarpPolicy::Fixed(McChunkMode::Legacy),
    )
    .unwrap();
    let specs: [_; SLOTS] = std::array::from_fn(|i| ChainInitSpec {
        seed: 42,
        ligand_identity_hash: 17,
        logical_chain_id: i,
        eval_budget: Some(quotas[i]),
    });
    baseline.init_chains_with_specs(&starts, &specs).unwrap();
    let hard = baseline
        .run_chunk(
            grids.reference(),
            McChunkOptions {
                local_opt: local,
                chunk_steps: 5,
                ..McChunkOptions::default()
            },
        )
        .unwrap();
    for i in (0..16).step_by(4) {
        assert_eq!(end.chains[i], hard.chains[i], "hard slot {i}");
    }
    eprintln!(
        "steric MC 16-slot regression: {} evaluations, {:?}, device {:.3} ms",
        full.total_evaluations,
        full.successful_buffer_traffic().unwrap(),
        full.kernel_ms
    );
}

#[cfg(test)]
pub(super) fn check_observed_torsions(
    session: &crate::CudaSession,
    header: FdGridHeaderF32,
    ligand: &LocalOptLigandDesc,
    poses: &[LocalOptPoseF32],
) {
    let site = CudaScoringProfile::Vina.xs_site(0, [1., 1., 1.]).unwrap();
    let (grids, _) = GpuStericGrid::build(session, header, &[site]).unwrap();
    let starts = std::array::from_fn(|i| poses[i % poses.len()].clone());
    let local = LocalOptOptions {
        max_evaluations: 16,
        ..LocalOptOptions::default()
    };
    let build =
        || GpuStericEpoch::new(&grids, ligand, 42, 17, &starts, [128; SLOTS], local).unwrap();
    let mut watched = build();
    let init = checked_interval(&mut watched, 0, true);
    let chunk = checked_interval(&mut watched, 2, false);
    assert_eq!(chunk.observation_copies, 2);
    assert_eq!(chunk.observation_bytes, 6 * 16 * (88 + 8 * 4));
    assert_eq!(chunk.snapshot.chains, build().advance(2).unwrap().chains);
    assert!(chunk.observations.iter().any(|s| s.pose.is_some()));
    for (i, chain) in chunk.snapshot.chains.iter().enumerate() {
        let last = init
            .observations
            .iter()
            .chain(&chunk.observations)
            .rev()
            .find(|s| s.slot == i && s.accepted);
        if chain.state.initialized == 1 {
            let pose = last.unwrap().pose.as_ref().unwrap();
            assert_eq!(pose.torsions.len(), 8);
            assert_eq!(*pose, chain.cur_pose);
        } else {
            assert!(last.is_none());
        }
    }
    // Run two eight-proposal epochs with real torsion state and verify
    // that exchanges consume neither proposal indices nor MC draws.
    let mut re = GpuStericEpoch::new(&grids, ligand, 42, 17, &starts, [512; SLOTS], local).unwrap();
    for odd in [false, true] {
        let prior = re.advance_observed(8).unwrap().snapshot;
        let exchanged = re.exchange(odd, [0.5; SLOTS]).unwrap();
        assert_eq!(exchanged.attempted_pairs, if odd { 4 } else { 8 });
        for (i, c) in exchanged.snapshot.chains.iter().enumerate() {
            let j = i ^ if odd { 3 } else { 1 };
            assert_eq!(c.best_pose, prior.chains[i].best_pose);
            assert!(
                c.cur_pose == prior.chains[i].cur_pose || c.cur_pose == prior.chains[j].cur_pose
            );
        }
    }
    // Switching capture off and on again cannot leave stale interval entries.
    let skipped = watched.advance(1).unwrap();
    let gap = watched.advance_observed(0).unwrap();
    assert_eq!(gap.snapshot.chains, skipped.chains);
    assert!(gap.observations.is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_epoch_rejects_padding_and_unbounded_slots() {
        let h = FdGridHeaderF32 {
            spacing: 0.5,
            nx: 5,
            ny: 5,
            nz: 5,
            num_types: 19,
            box_max_x: 2.0,
            box_max_y: 2.0,
            box_max_z: 2.0,
            ..Default::default()
        };
        let mut quotas = [1; SLOTS];
        quotas[0] = 0;
        validate_epoch(h, GridProjection::Lattice, &quotas).unwrap();
        for slot in 0..16 {
            assert_eq!(
                GpuStericEpoch::lambda(slot),
                Some([1., 0.8, 0.6, 0.4][slot % 4])
            );
        }
        assert_eq!(GpuStericEpoch::lambda(16), None);
        assert_eq!(GpuStericEpoch::lambda(usize::MAX), None);
        for grid in [
            FdGridHeaderF32 {
                box_min_x: 0.1,
                ..h
            },
            FdGridHeaderF32 {
                box_max_y: 1.75,
                ..h
            },
            FdGridHeaderF32 { nz: 0, ..h },
        ] {
            assert!(validate_epoch(grid, GridProjection::Lattice, &quotas).is_err());
            assert_eq!(
                validate_epoch(grid, GridProjection::SearchBox, &quotas).is_ok(),
                grid.nz != 0
            );
        }
        quotas[SLOTS - 1] = u32::MAX;
        assert!(validate_epoch(h, GridProjection::SearchBox, &quotas).is_err());
        assert!(validate_epoch(h, GridProjection::Lattice, &quotas).is_err());
    }
}
