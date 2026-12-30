//! Single-device steric v1. The device owns the random walk. The reference
//! controller consumes bounded intervals and owns the two promotion phases.

use super::*;
use crate::manifest::{StericSummary, StericTransfers};
use fd_cuda::{GpuStericEpoch, GpuStericGrid, StericHardMinimum, StericObservation, StericRestart};
use fd_optim::mc_search::steric_bank::resident::{
    run_steric_cooperative_resident, run_steric_cooperative_resident_re, HardRestart,
    ResidentExchange, ResidentExplorer, ResidentSolve,
};

const INVALID: SearchError =
    SearchError::EvaluatorMismatch("inconsistent cooperative CUDA interval");
const SLOTS: usize = STERIC_COOPERATIVE_WALKERS;

struct Explorer<'a> {
    system: &'a MolecularSystem,
    grids: &'a GpuStericGrid,
    ligand: LocalOptLigandDesc,
    epoch: Option<GpuStericEpoch<'a>>,
    transfers: StericTransfers,
    timing: CudaExecutionSummary,
    device_error: Option<String>,
    serial_promotion: bool,
    #[cfg(test)]
    initial_calls: [usize; SLOTS],
}

fn require_recipe(cfg: &SearchConfig) -> Result<(), SearchError> {
    let defaults = McChunkOptions::default();
    let m = cfg.mutation_probs;
    if cfg.num_chains != SLOTS
        || cfg.local_opt.variant != OptimizerVariant::Opt00Bfgs
        || cfg.temperature_energy as f32 != defaults.temperature_energy
        || cfg.translation_step_angstrom as f32 != defaults.translation_step_angstrom
        || cfg.rotation_step_rad as f32 != defaults.rotation_step_rad
        || cfg.torsion_step_rad as f32 != defaults.torsion_step_rad
        || m.translation as f32 != defaults.prob_translation
        || m.rotation as f32 != defaults.prob_rotation
        || m.torsion as f32 != defaults.prob_torsion
        || cfg.search_box.feasibility_tolerance_angstrom
            != fd_cli::cpu_runtime::FEASIBILITY_BOX_TOLERANCE_ANGSTROM
    {
        return Err(SearchError::InvalidConfig(
            "unsupported resident steric walk settings",
        ));
    }
    Ok(())
}

fn restart(r: &HardRestart, system: &MolecularSystem) -> Result<StericRestart, SearchError> {
    let minimum = if let Some(m) = &r.replacement {
        if m.energy.constraint_penalty != 0.0 || m.candidate_id == 0 {
            return Err(INVALID);
        }
        Some(StericHardMinimum {
            pose: cuda_opt_start(&m.pose, system)?,
            inter_energy: m.energy.intermolecular as f32,
            intra_energy: m.energy.intramolecular as f32,
            box_penalty: m.energy.box_penalty as f32,
            total_energy: m.energy.search_objective as f32,
            max_box_violation: m.max_box_violation_angstrom as f32,
            gradient_norm: m.gradient_norm as f32,
        })
    } else {
        None
    };
    Ok(StericRestart {
        slot: r.slot,
        proposal_index: u32::try_from(r.proposal_index).map_err(|_| INVALID)?,
        minimum,
    })
}

fn device_failure(detail: &mut Option<String>) -> impl FnMut(CudaError) -> SearchError + '_ {
    |error| {
        *detail = Some(error.to_string());
        INVALID
    }
}

fn account_readback(
    t: &mut StericTransfers,
    chunk: &fd_cuda::McChunkResult,
    bytes: u64,
) -> Result<(), CudaError> {
    // This cumulative counter survived readback even if the transfer shape
    // or a subsequent observation cannot be decoded.
    t.device_evaluations = chunk.total_evaluations;
    let traffic = chunk.successful_buffer_traffic()?;
    let overflow = || CudaError::InvalidInput("cooperative CUDA transfer accounting overflow");
    t.interval_launches = t.interval_launches.checked_add(1).ok_or_else(overflow)?;
    t.interval_htod_bytes = t
        .interval_htod_bytes
        .checked_add(traffic.htod_bytes)
        .ok_or_else(overflow)?;
    t.observation_bytes = t
        .observation_bytes
        .checked_add(bytes)
        .ok_or_else(overflow)?;
    t.interval_dtoh_bytes = t
        .interval_dtoh_bytes
        .checked_add(traffic.dtoh_bytes)
        .and_then(|n| n.checked_add(bytes))
        .ok_or_else(overflow)?;
    Ok(())
}

fn receipt(row: StericObservation, system: &MolecularSystem) -> Result<ResidentSolve, CudaError> {
    let slot = row.slot;
    // Observation rows carry a slot, not a measured multiplier. Translate
    // the CUDA contract into reference levels for the controller to check.
    let bad_level = || CudaError::InvalidInput("invalid cooperative CUDA Hamiltonian slot");
    let lambda = GpuStericEpoch::lambda(slot).ok_or_else(bad_level)?;
    let lambda_index = fd_optim::search_strategy::REPLICA_LAMBDAS_V2
        .iter()
        .position(|&level| level as f32 == lambda)
        .ok_or_else(bad_level)?;
    let proposal_index = row.proposal as usize;
    let initialization = row.initialization.map(|i| i as usize);
    let accepted = row.accepted;
    let work = LocalOptWork::joint(row.summary.evaluations as usize);
    let result = match row.into_local_result()? {
        Some(solve) => cuda_opt_outcome(solve, system),
        None => Err(SearchError::Evaluation(EvalError::InvalidInput(
            "resident local solve failed",
        ))),
    };
    Ok(ResidentSolve {
        slot,
        lambda_index,
        proposal_index,
        initialization,
        accepted,
        receipt: CountedLocalOptResult::complete(result, work),
    })
}

impl ResidentExplorer for Explorer<'_> {
    fn supports_exchange(&self) -> bool {
        true
    }
    fn batch_promotions(&self) -> bool {
        !self.serial_promotion
    }

    fn begin_epoch(
        &mut self,
        cfg: &SearchConfig,
        quotas: [usize; SLOTS],
        changes: Option<&[HardRestart]>,
    ) -> Result<(), SearchError> {
        let mut checked = [0; SLOTS];
        for (slot, value) in quotas.into_iter().enumerate() {
            checked[slot] = u32::try_from(value).map_err(|_| INVALID)?;
        }
        let error = device_failure(&mut self.device_error);
        if let Some(restarts) = changes {
            let updates: Vec<_> = restarts
                .iter()
                .map(|r| restart(r, self.system))
                .collect::<Result<_, _>>()?;
            let uploaded = self
                .epoch
                .as_mut()
                .ok_or(INVALID)?
                .begin_suffix(checked, &updates)
                .map_err(error)?;
            self.timing.htod_ms += uploaded.upload_ms;
            self.transfers.checkpoint_bytes = uploaded.bytes;
            self.transfers.checkpoint_copies = uploaded.copies;
            self.transfers.checkpoint_upload_ns = (uploaded.upload_ms * 1e6).round() as u64;
        } else {
            require_recipe(cfg)?;
            if self.epoch.is_some() {
                return Err(INVALID);
            }
            let starts: [_; SLOTS] = resident_chain_starts(cfg, self.system)
                .map_err(|_| INVALID)?
                .try_into()
                .map_err(|_| INVALID)?;
            #[cfg(test)]
            if std::env::var_os("FD_TEST_POPULATION_TRACE").is_some() {
                eprintln!(
                    "start_hash {}",
                    sha256_hex(format!("{starts:?}").as_bytes())
                );
            }
            let resolved = build_resident_chunk_options(cfg).map_err(|_| INVALID)?;
            let n = u32::try_from(
                cfg.max_init_retries_per_chain
                    .checked_add(1)
                    .ok_or(INVALID)?,
            )
            .map_err(|_| INVALID)?;
            let e = GpuStericEpoch::new(
                self.grids,
                &self.ligand,
                cfg.seed,
                cfg.ligand_identity_hash,
                &starts,
                checked,
                resolved.local_opt,
            )
            .and_then(|epoch| epoch.with_search_limits(n, resolved.feasibility_tolerance))
            .map_err(error)?;
            self.timing.htod_ms += e.initial_upload_ms();
            self.epoch = Some(e);
        }
        Ok(())
    }

    fn exchange(
        &mut self,
        round: usize,
        draws: [f64; SLOTS],
    ) -> Result<ResidentExchange, SearchError> {
        let mut error = device_failure(&mut self.device_error);
        let x = self
            .epoch
            .as_mut()
            .ok_or(INVALID)?
            .exchange(round % 2 == 1, draws)
            .map_err(&mut error)?;
        let chunk = &x.snapshot;
        self.timing.batches_executed += 1;
        self.timing.kernel_ms += chunk.kernel_ms;
        self.timing.htod_ms += chunk.htod_ms;
        self.timing.dtoh_ms += chunk.dtoh_ms;
        let t = &mut self.transfers;
        account_readback(t, chunk, 0).map_err(error)?;
        // Separate synchronous threshold and outcome copies are included in
        // traffic and search wall, not in the interval's CUDA event times.
        t.interval_htod_bytes = t
            .interval_htod_bytes
            .checked_add(size_of::<[f64; SLOTS]>() as u64)
            .ok_or(INVALID)?;
        t.interval_dtoh_bytes = t
            .interval_dtoh_bytes
            .checked_add(size_of::<[u32; SLOTS]>() as u64)
            .ok_or(INVALID)?;
        t.exchange_launches += 1;
        Ok(ResidentExchange {
            attempted_pairs: x.attempted_pairs as usize,
            accepted_pairs: x.accepted_pairs as usize,
            invalid_destinations: x.invalid_destinations as usize,
        })
    }

    fn advance(&mut self, steps: usize) -> Result<Vec<ResidentSolve>, SearchError> {
        let mut error = device_failure(&mut self.device_error);
        let interval = self
            .epoch
            .as_mut()
            .ok_or(INVALID)?
            .advance_observed(u32::try_from(steps).map_err(|_| INVALID)?)
            .map_err(&mut error)?;
        let chunk = &interval.snapshot;
        self.timing.batches_executed += 1;
        self.timing.kernel_ms += chunk.kernel_ms;
        self.timing.htod_ms += chunk.htod_ms;
        self.timing.dtoh_ms += chunk.dtoh_ms + interval.observation_read_ms;
        account_readback(
            &mut self.transfers,
            chunk,
            interval.observation_bytes as u64,
        )
        .map_err(&mut error)?;
        #[cfg(test)]
        if std::env::var_os("FD_TEST_POPULATION_TRACE").is_some() {
            for row in &interval.observations {
                eprintln!(
                    "observed {} {} {:?} {} {:?} {}",
                    row.slot,
                    row.proposal,
                    row.initialization,
                    row.accepted,
                    row.summary,
                    sha256_hex(format!("{:?}", row.pose).as_bytes())
                );
            }
        }
        #[cfg(test)]
        for row in &interval.observations {
            if row.initialization.is_some() {
                self.initial_calls[row.slot] += row.summary.evaluations as usize;
            }
        }
        interval
            .observations
            .into_iter()
            .map(|r| receipt(r, self.system))
            .collect::<Result<_, _>>()
            .map_err(error)
    }
}

/// Bound a historical slot-8 initialization discrepancy by replaying a
/// fixed upload with progressively larger evaluation quotas. Each replay
/// gets a fresh workspace, but keeps the same grid and the other 15 starts.
/// A truncated solve exposes its returned best state, not every trial.
#[cfg(test)]
fn probe_initialization(prepared: &PreparedDock, grids: &GpuStericGrid) -> usize {
    let cfg = &prepared.search_cfg;
    assert_eq!(cfg.seed, 3042);
    let ligand = build_cuda_ligand_desc(
        &prepared.ligand,
        &prepared.system,
        prepared.cfg.scoring.profile(),
    )
    .unwrap();
    let mut starts: [_; SLOTS] = resident_chain_starts(cfg, &prepared.system)
        .unwrap()
        .try_into()
        .unwrap();
    // Earlier populations can diverge across builds and donate different
    // poses to 0/4. Remove that confound only for this diagnostic control.
    if std::env::var_os("FD_TEST_PREFIX_NO_CARRY").is_some() {
        let mut original = cfg.clone();
        original.initial_poses = None;
        let raw = resident_chain_starts(&original, &prepared.system).unwrap();
        for slot in [0, 4] {
            starts[slot] = raw[slot].clone();
        }
    }
    let bits = |pose: &fd_cuda::LocalOptPoseF32| {
        pose.translation
            .iter()
            .chain(&pose.orientation)
            .chain(&pose.torsions)
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let input: Vec<_> = starts
        .iter()
        .flat_map(bits)
        .flat_map(u32::to_le_bytes)
        .collect();
    let options = build_resident_chunk_options(cfg).unwrap();
    eprintln!(
        "prefix_input {} {}",
        sha256_hex(&input),
        grids.reference().ptx_source()
    );
    let mut differences = 0;
    for cap in 1..=48 {
        let mut baseline = None;
        for repeat in 0..32 {
            let mut epoch = GpuStericEpoch::new(
                grids,
                &ligand,
                cfg.seed,
                cfg.ligand_identity_hash,
                &starts,
                [cap; SLOTS],
                options.local_opt,
            )
            .unwrap()
            .with_search_limits(1, options.feasibility_tolerance)
            .unwrap();
            let run = epoch.advance_observed(0).unwrap();
            assert_eq!(run.observations.len(), SLOTS);
            let row = run.observations.iter().find(|o| o.slot == 8).unwrap();
            assert_eq!((row.initialization, row.proposal), (Some(0), 0));
            let s = &row.summary;
            assert!((1..=cap).contains(&s.evaluations));
            let energy = [
                s.inter_energy,
                s.intra_energy,
                s.box_penalty,
                s.total_energy,
                s.gradient_norm,
                s.max_box_violation,
            ]
            .map(f32::to_bits);
            let work = [s.iterations, s.evaluations, s.line_search_steps, s.status];
            let signature = (energy, work, row.accepted, row.pose.as_ref().map(bits));
            if let Some(reference) = &baseline {
                if reference != &signature {
                    differences += 1;
                    eprintln!("prefix_drift {cap} {repeat} {signature:?}");
                }
            } else {
                eprintln!("prefix_reference {cap} {signature:?}");
                baseline = Some(signature);
            }
        }
    }
    eprintln!(
        "prefix_complete comparisons={} differences={differences}",
        48 * 31
    );
    differences
}

#[cfg(test)]
fn crossover_fixture(name: &str, cap: &str) -> PreparedDock {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name);
    let cfg = parse_dock_args(
        &[
            "--backend",
            "cuda",
            "--receptor",
            dir.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            dir.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            dir.join("box.json").to_str().unwrap(),
            "--out-dir",
            "unused-re8-crossover",
            "--policy-preset",
            "steric-cooperative-v1",
            "--benchmark-steric-re8",
            "--search-evaluation-budget",
            cap,
            "--local-evals",
            "48",
            "--seed",
            "42",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    PreparedDock::prepare(&cfg).unwrap()
}

#[cfg(test)]
#[test]
#[ignore = "requires one NVIDIA CUDA device"]
fn live_resident_re8_crossover_debits_hard_suffix() {
    let session = CudaSession::new(0).unwrap();
    let prepared = crossover_fixture("10gs", "32768");
    let budget = MULTISEED_DEVICE_BUDGET_BYTES;
    let grid = DockGrid::build_internal(&prepared, Some(&session), true, budget).unwrap();
    let GridData::Cooperative(grids) = &grid.data else {
        panic!("expected paired CUDA grids")
    };
    for crossover in [false, true] {
        let run = prepared
            .resident_search_impl(grids, &session, grid.charge, budget, crossover)
            .unwrap();
        let summary = run.cooperative.unwrap();
        let d = &summary.diagnostics;
        let work = summary.accounting.total_joint_evaluations;
        assert!(summary.transfers.is_some() && !run.search.candidates.is_empty());
        assert!(d.exchange_attempts > 0 && d.exchange_interval == 8);
        assert_eq!(d.cross_joint_evaluations, 2 * d.exchange_attempts);
        assert_eq!(
            work,
            d.search_work.joint_evaluations + d.promotion_work.joint_evaluations
        );
        assert!(work <= 32768);
        eprintln!(
            "10gs work={work} exchanges={} children={:?} fresh_calls={} modes={}",
            d.exchange_attempts,
            d.crossover,
            d.detail.fresh_restart.joint_evaluations,
            run.search.candidates.len()
        );
        if crossover {
            let c = d.crossover.unwrap();
            assert_eq!(c.attempted, 2);
            assert!(c.installed <= c.attempted);
            assert_eq!(c.evaluations, d.detail.fresh_restart.joint_evaluations);
            assert!(c.evaluations > 0 && c.evaluations <= 96);
        } else {
            assert!(d.crossover.is_none());
        }
    }
}

#[cfg(test)]
fn contact_partner(system: &MolecularSystem, bank: &[&CandidatePose]) -> usize {
    use fd_scoring::interaction_fingerprint::{contact_fingerprint, ContactBudget, HeavyAtomSite};
    let receptor: Vec<_> = system
        .receptor_sites
        .iter()
        .map(|(p, site)| HeavyAtomSite::new(site.atom_index, *p))
        .collect();
    let fingerprint = |pose: &CandidatePose| {
        let ligand: Vec<_> = system
            .ligand_sites
            .iter()
            .map(|site| HeavyAtomSite::new(site.atom_index, pose.atom_coords[site.atom_index]))
            .collect();
        contact_fingerprint(
            &receptor,
            &ligand,
            4.5,
            ContactBudget::new(16384, 1_000_000, 65536),
        )
        .unwrap()
        .contacts()
        .iter()
        .map(|c| (c.receptor_atom_id, c.ligand_atom_id))
        .collect::<std::collections::BTreeSet<_>>()
    };
    let first = fingerprint(bank[0]);
    let mut best = 1;
    let mut similarity = f64::INFINITY;
    if !first.is_empty() {
        for (rank, pose) in bank.iter().enumerate().skip(1) {
            let other = fingerprint(pose);
            if !other.is_empty() {
                let score =
                    first.intersection(&other).count() as f64 / first.union(&other).count() as f64;
                if score < similarity {
                    best = rank;
                    similarity = score;
                }
            }
        }
    }
    best
}

/// A fresh population owns each epoch. Only poses from the same prepared
/// ligand cross the boundary; never reuse energies, gradients or walker state.
#[cfg(test)]
#[test]
#[ignore = "requires one NVIDIA CUDA device"]
fn live_resident_re8_four_populations_recharge_elites() {
    const CAP: usize = 16_384;
    let session = CudaSession::new(0).unwrap();
    let budget = MULTISEED_DEVICE_BUDGET_BYTES;
    for name in ["10gs", "1hsg"] {
        let mut prepared = crossover_fixture(name, &CAP.to_string());
        let grid = DockGrid::build_internal(&prepared, Some(&session), true, budget).unwrap();
        let GridData::Cooperative(grids) = &grid.data else {
            panic!("expected paired CUDA grids")
        };
        let template = prepared.search_cfg.clone();
        for carry in ["none", "elite", "novel"] {
            let mut total = 0usize;
            let mut partner_rank = 0;
            let mut previous: Vec<Pose> = Vec::new();
            for epoch in 0..4 {
                let mut cfg = template.clone();
                cfg.seed += 1000 * epoch;
                cfg.max_init_retries_per_chain = 0;
                let mut starts: Vec<_> = resident_chain_starts(&cfg, &prepared.system)
                    .unwrap()
                    .iter()
                    .map(|raw| {
                        fd_cli::cuda_runtime::cuda_pose_geometry(raw, &prepared.system)
                            .unwrap()
                            .0
                    })
                    .collect();
                assert_eq!(starts.len(), SLOTS);
                let inserted = if carry != "none" { previous.len() } else { 0 };
                for (i, elite) in previous.iter().take(inserted).enumerate() {
                    starts[4 * i] = elite.clone();
                }
                cfg.initial_poses = Some(starts);
                prepared.search_cfg = cfg;
                if name == "10gs"
                    && carry == "novel"
                    && epoch == 3
                    && std::env::var_os("FD_TEST_PREFIX_PROBE").is_some()
                {
                    assert_eq!(
                        probe_initialization(&prepared, grids),
                        0,
                        "initialization trace drift"
                    );
                }
                if std::env::var_os("FD_TEST_POPULATION_TRACE").is_some() {
                    eprintln!("trace_begin {name} {carry} {epoch}");
                }
                let run = prepared
                    .resident_search_impl(grids, &session, grid.charge, budget, true)
                    .unwrap();
                let summary = run.cooperative.unwrap();
                let d = &summary.diagnostics;
                let work = summary.accounting.total_joint_evaluations;
                assert!(summary.transfers.is_some() && work <= CAP);
                assert_eq!(
                    work,
                    d.search_work.joint_evaluations + d.promotion_work.joint_evaluations
                );
                assert_eq!(d.cross_joint_evaluations, 2 * d.exchange_attempts);
                assert_eq!(d.exchange_interval, 8);
                assert!(d.detail.initialization.joint_evaluations >= SLOTS);
                let children = d.crossover.unwrap();
                assert!(children.installed <= children.attempted);
                assert!(children.evaluations <= d.detail.fresh_restart.joint_evaluations);
                total = total.checked_add(work).unwrap();
                let bank: Vec<_> = run
                    .search
                    .candidates
                    .iter()
                    .filter(|x| x.feasible)
                    .take(4)
                    .collect();
                assert!(bank.len() >= 2);
                let bits: Vec<_> = run
                    .search
                    .candidates
                    .iter()
                    .flat_map(|c| c.heavy_coords.iter())
                    .flat_map(|p| [p.x, p.y, p.z])
                    .flat_map(f64::to_le_bytes)
                    .collect();
                eprintln!("population {name} carry={carry} epoch={epoch} seed={} inserted={inserted} partner_rank={partner_rank} work={work} init={} exchange={} children={} child_calls={} failed_solves={} modes={} coords={}",prepared.search_cfg.seed,d.detail.initialization.joint_evaluations,d.exchange_attempts,children.installed,children.evaluations,d.detail.failed_solves,run.search.candidates.len(),sha256_hex(&bits));
                if carry != "none" && epoch < 3 {
                    let partner = if carry == "novel" {
                        contact_partner(&prepared.system, &bank)
                    } else {
                        1
                    };
                    partner_rank = partner + 1;
                    previous = vec![bank[0].pose.clone(), bank[partner].pose.clone()];
                }
            }
            assert!(total <= 4 * CAP);
        }
    }
}

#[test]
fn hard_restart_keeps_the_device_total_across_the_fp64_controller() {
    use fd_optim::mc_search::steric_bank::resident::HardMinimum;

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    let system = fd_chem::build_molecular_system(
        &load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap(),
        &load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap(),
        load_box_json(dir.join("box.json").to_str().unwrap()).unwrap(),
        VinaPairScorer::default(),
    )
    .unwrap();
    // Each half-ULP vanishes in a separate FP32 addition. Adding the
    // widened components and then casting back would move the donor one ULP.
    let half = f32::EPSILON / 2.;
    let row = StericObservation {
        slot: 0,
        proposal: 1,
        initialization: None,
        accepted: true,
        pose: Some(LocalOptPoseF32 {
            translation: [0.; 3],
            orientation: [1., 0., 0., 0.],
            torsions: vec![0.; system.kinematics.joints().len()],
        }),
        summary: fd_cuda::FdLocalOptSummaryF32 {
            inter_energy: 1.,
            intra_energy: half,
            box_penalty: half,
            total_energy: 1.,
            evaluations: 3,
            ..Default::default()
        },
    };
    let outcome = receipt(row, &system).unwrap().receipt.result.unwrap();
    let e = outcome.energy;
    let recomputed = (e.intermolecular + e.intramolecular + e.box_penalty) as f32;
    assert_eq!(recomputed, 1. + f32::EPSILON);
    assert_eq!(e.search_objective, 1.);
    let donor = HardRestart {
        slot: 8,
        proposal_index: 2,
        replacement: Some(HardMinimum {
            candidate_id: 1,
            pose: outcome.pose,
            energy: e,
            gradient_norm: outcome.gradient_norm,
            max_box_violation_angstrom: 0.,
        }),
    };
    let m = restart(&donor, &system).unwrap().minimum.unwrap();
    assert_eq!(m.total_energy, 1.);
    assert_eq!(
        m.inter_energy + m.intra_energy + m.box_penalty,
        m.total_energy
    );
}

#[cfg(test)]
#[test]
fn malformed_readback_keeps_measured_work_and_the_driver_diagnostic() {
    let chunk = fd_cuda::McChunkResult {
        include_current: true,
        chains: Vec::new(),
        best_feasible_chain: None,
        total_evaluations: 37,
        total_iterations: 11,
        htod_ms: 0.0,
        kernel_ms: 0.0,
        dtoh_ms: 0.0,
        total_ms: 0.0,
    };
    let mut transfers = StericTransfers::default();
    let mut detail = None;
    let result = account_readback(&mut transfers, &chunk, 0).map_err(device_failure(&mut detail));
    assert!(result.is_err());
    assert_eq!(
        detail,
        Some(chunk.successful_buffer_traffic().unwrap_err().to_string())
    );
    assert_eq!(transfers.device_evaluations, 37);
    assert_eq!(transfers.interval_launches, 0);
}

impl PreparedDock {
    /// The hard solver is live at both boundaries. Its storage cannot be
    /// borrowed by the walk, which retains all soft and best states.
    pub(super) fn cooperative_bytes(&self, budget: u64) -> Result<(u64, usize), (u8, String)> {
        let (header, _) = fd_cli::cuda_runtime::cuda_grid_header(&self.system, self.cfg.spacing)?;
        let grid = GpuStericGrid::resident_bytes(header).map_err(|e| usage_err(e.to_string()))?;
        let nt = self.ligand.active_torsion_count;
        let bytes = GpuStericEpoch::observation_bytes_with_attempts(
            nt,
            u32::try_from(
                self.search_cfg
                    .max_init_retries_per_chain
                    .checked_add(1)
                    .ok_or_else(|| usage_err("invalid initialization quota"))?,
            )
            .map_err(|_| usage_err("invalid initialization quota"))?,
        )
        .map_err(|e| usage_err(e.to_string()))?;
        let overflow = || usage_err("cooperative device workspace size overflow");
        let moving = self
            .system
            .kinematics
            .joints()
            .iter()
            .try_fold(0usize, |n, j| n.checked_add(j.moving_atoms.len()))
            .ok_or_else(overflow)?;
        let resident = GpuMcWorkspace::estimate_workspace_device_bytes(
            SLOTS,
            self.ligand.atoms.len(),
            nt,
            moving,
            self.system.intra_pairs.len(),
        )
        .ok_or_else(overflow)?;
        let hard = self.cuda_workspace_device_bytes().ok_or_else(overflow)?;
        let exchange = if self.cfg.opt_ins.steric_re8 {
            (size_of::<[f64; SLOTS]>() + size_of::<[u32; SLOTS]>()) as u64
        } else {
            0
        };
        let total = [grid as u64, bytes as u64, resident, hard, exchange]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(overflow)?;
        if total > budget {
            return Err(usage_err(format!("cooperative grids and workspaces require {total} bytes, over the {budget}-byte device limit")));
        }
        Ok((total, grid / 2))
    }

    pub(super) fn search_resident_cooperative(
        &self,
        grids: &GpuStericGrid,
        session: &CudaSession,
        charge: GridCharge,
        device_budget: u64,
    ) -> Result<SearchRun, SearchFailure> {
        self.resident_search_impl(
            grids,
            session,
            charge,
            device_budget,
            #[cfg(test)]
            false,
        )
    }

    fn resident_search_impl(
        &self,
        grids: &GpuStericGrid,
        session: &CudaSession,
        charge: GridCharge,
        device_budget: u64,
        #[cfg(test)] crossover: bool,
    ) -> Result<SearchRun, SearchFailure> {
        let search = &self.search_cfg;
        let cap = search
            .max_total_evaluations
            .ok_or_else(|| usage_err("missing cooperative evaluation cap"))?;
        let (device_payload_bytes, repulsion_grid_bytes) = self.cooperative_bytes(device_budget)?;
        let start = Instant::now();
        let hard = self.ensemble_gpu_evaluator(grids.reference(), session, device_budget)?;
        let info = session.device_info();
        let mut explorer = Explorer {
            system: &self.system,
            grids,
            ligand: build_cuda_ligand_desc(&self.ligand, &self.system, self.cfg.scoring.profile())?,
            epoch: None,
            transfers: StericTransfers {
                device_payload_bytes,
                ..Default::default()
            },
            timing: CudaExecutionSummary {
                device_ordinal: self.cfg.device_ordinal,
                device_name: info.name.clone(),
                driver_version: info.driver_version,
                compute_capability: (info.compute_major, info.compute_minor),
                ptx_source: grids.reference().ptx_source().to_owned(),
                kernel_mapping: format!(
                    "steric-warp-per-chain+hard-{}",
                    grid_kernel_mapping_label(hard.mapping)
                ),
                batches_executed: 0,
                grid_upload_ms: charge.htod_ms,
                grid_kernel_ms: charge.kernel_ms,
                grid_validate_dtoh_ms: charge.dtoh_ms,
                htod_ms: 0.,
                kernel_ms: 0.,
                dtoh_ms: 0.,
            },
            device_error: None,
            serial_promotion: self.cfg.opt_ins.steric_control,
            #[cfg(test)]
            initial_calls: [0; SLOTS],
        };
        let valid = self.cooperative_geometry();
        let (run, lineage_note) = self.with_cooperative_trace(|observer| {
            #[cfg(test)]
            if crossover {
                assert!(self.cfg.opt_ins.steric_re8 && observer.is_none());
                return fd_optim::mc_search::steric_bank::resident::run_resident_crossover_re8(
                    &mut explorer,
                    &hard,
                    search,
                    &valid,
                    None,
                );
            }
            if self.cfg.opt_ins.steric_re8 {
                run_steric_cooperative_resident_re(
                    &mut explorer,
                    &hard,
                    search,
                    &valid,
                    observer,
                    None,
                    std::num::NonZeroUsize::new(8).unwrap(),
                )
            } else {
                run_steric_cooperative_resident(
                    &mut explorer,
                    &hard,
                    search,
                    &valid,
                    observer,
                    None,
                )
            }
        })?;
        let search_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut timing = explorer.timing;
        let mut transfer = explorer.transfers;
        if let Some(t) = hard.timing_acc.into_inner() {
            timing.batches_executed += t.batches_executed;
            transfer.hard_solve_batches = t.batches_executed;
            timing.htod_ms += t.htod_ms;
            timing.kernel_ms += t.kernel_ms;
            timing.dtoh_ms += t.dtoh_ms;
        }
        let observed = hard
            .observed_evaluations
            .get()
            .checked_add(transfer.device_evaluations as usize)
            .ok_or_else(|| exec_err("cooperative evaluation count overflow"))?;
        let failure = |reason: String, complete: bool| SearchFailure {
            total_evaluations: observed,
            evaluations_complete: complete,
            resident_proposals: None,
            search_ms,
            cuda_htod_ms: timing.htod_ms,
            cuda_kernel_ms: timing.kernel_ms,
            cuda_dtoh_ms: timing.dtoh_ms,
            ..exec_err(format!("{STERIC_COOPERATIVE_V1} CUDA: {reason}")).into()
        };
        if let Some(message) = explorer
            .device_error
            .or_else(|| hard.fatal_cuda_error.into_inner())
        {
            return Err(failure(format!("{message}{lineage_note}"), false));
        }
        let (counted, diagnostics) = run.map_err(|e| {
            let complete = e.task_work == [LocalOptWork::joint(observed)]
                && e.task_unresolved_evaluations == [0]
                && e.task_indeterminate_evaluations == [false];
            failure(format!("{}{lineage_note}", e.error), complete)
        })?;
        let work = &diagnostics.detail;
        #[cfg(test)]
        if crossover && search.initial_poses.is_some() {
            assert_eq!(search.max_init_retries_per_chain, 0);
            assert_eq!(
                explorer.initial_calls.iter().sum::<usize>(),
                work.initialization.joint_evaluations
            );
            for slot in [0, 4] {
                assert!(explorer.initial_calls[slot] > 0);
                assert_eq!(GpuStericEpoch::lambda(slot), Some(1.0));
            }
            eprintln!(
                "hard initialization calls: {},{}",
                explorer.initial_calls[0], explorer.initial_calls[4]
            );
        }
        if observed > cap
            || counted.work != LocalOptWork::joint(observed)
            || work
                .initialization
                .joint_evaluations
                .checked_add(work.mutation.joint_evaluations)
                .and_then(|n| n.checked_add(diagnostics.cross_joint_evaluations))
                != Some(transfer.device_evaluations as usize)
            || diagnostics
                .promotion_work
                .joint_evaluations
                .checked_add(work.fresh_restart.joint_evaluations)
                != Some(hard.observed_evaluations.get())
        {
            return Err(failure(
                format!("cooperative evaluation receipt mismatch{lineage_note}"),
                false,
            ));
        }
        if !lineage_note.is_empty() {
            return Err(failure(lineage_note, true));
        }
        Ok(SearchRun {
            cooperative: Some(Box::new(StericSummary {
                diagnostics,
                accounting: counted.result.accounting.clone(),
                repulsion_grid_bytes,
                transfers: Some(transfer),
            })),
            search: counted.result,
            failed_energy_only_evaluations: 0,
            search_ms,
            cuda: Some(timing),
            charge,
        })
    }
}
