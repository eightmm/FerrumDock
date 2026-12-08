//! Shared-start, matched-cap S0 pilot against the existing host CUDA MC controller.
use super::*;
use crate::json_min::{into_object, take, take_serial, take_string, Parser, Value};
use fd_cuda::population::{
    run_resident_s0_csa, run_resident_s0_lga, ResidentCsaCandidate, ResidentCsaOptions,
    ResidentCsaParentSelection, ResidentCsaWork, ResidentLgaCandidate, ResidentLgaOptions,
};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};

const SEEDS: [u64; 3] = [42, 43, 44];
const STARTS: usize = 4;
const CAP: usize = 120;
const LOCAL: usize = 2;
const MODES: usize = 9;
const LGA_RATE: f64 = 0.25;
const ARMS: [&str; 3] = ["host-mc", "resident-csa", "resident-lga"];
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/pdb_complexes/1stp"
);

fn crystal(ligand: &PreparedMolecule, heavy: &[usize]) -> Vec<Vec3> {
    let json = fs::read_to_string(Path::new(FIXTURE).join("crystal_ligand_heavy.json")).unwrap();
    let Value::Array(records) = Parser::new(&json).parse_document().unwrap() else {
        panic!("expected a crystal heavy-atom array");
    };
    let mut mapped = BTreeMap::new();
    for record in records {
        let mut row = into_object(record, "crystal atom").unwrap();
        let serial = take_serial(&mut row, "serial").unwrap();
        let element = take_string(&mut row, "element").unwrap();
        let Value::Array(coords) = take(&mut row, "coords").unwrap() else {
            panic!("expected crystal coordinates");
        };
        let [Value::Number(x), Value::Number(y), Value::Number(z)] = coords.as_slice() else {
            panic!("expected three crystal coordinate scalars");
        };
        assert!(mapped
            .insert(serial, (element, Vec3::new(*x, *y, *z)))
            .is_none());
    }
    assert_eq!(mapped.len(), heavy.len());
    heavy
        .iter()
        .map(|&i| {
            let atom = &ligand.atoms[i];
            let (element, coords) = mapped.remove(&atom.raw.serial).unwrap();
            assert_eq!(element, atom.element.symbol());
            coords
        })
        .collect()
}

struct ResidentCandidate<'a> {
    pose: &'a LocalOptPoseF32,
    objective: f64,
    key: (usize, usize, u64),
}

impl<'a> From<&'a ResidentCsaCandidate> for ResidentCandidate<'a> {
    fn from(c: &'a ResidentCsaCandidate) -> Self {
        Self {
            pose: &c.pose,
            objective: c.summary.total_energy.into(),
            key: (
                c.chain_id as usize,
                c.proposal_index as usize,
                c.candidate_id,
            ),
        }
    }
}

impl<'a> From<&'a ResidentLgaCandidate> for ResidentCandidate<'a> {
    fn from(c: &'a ResidentLgaCandidate) -> Self {
        Self {
            pose: &c.pose,
            objective: c.search_objective,
            key: (
                c.chain_id as usize,
                c.proposal_index as usize,
                c.candidate_id,
            ),
        }
    }
}

#[derive(Clone)]
struct Replayed {
    objective: f64,
    key: (usize, usize, u64),
    heavy: Vec<Vec3>,
}

impl DiversePoseCandidate for Replayed {
    fn sort_energy(&self) -> f64 {
        self.objective
    }

    fn heavy_coords(&self) -> &[Vec3] {
        &self.heavy
    }

    fn tie_break_key(&self) -> (usize, usize, u64) {
        self.key
    }
}

struct NativeReplay<'a> {
    reference: &'a FerrumPoseEvaluator,
    heavy: &'a [usize],
    cluster: ClusteringConfig,
    crystal: &'a [Vec3],
}

impl NativeReplay<'_> {
    fn candidates<'a>(
        &self,
        ranked: impl Iterator<Item = ResidentCandidate<'a>>,
        best: Option<ResidentCandidate<'a>>,
        translation_origin: Vec3,
        row: &mut PilotRow,
    ) -> (usize, Vec<String>) {
        let mut scratch = FerrumScratch::new();
        let mut successes = 0;
        let mut errors = Vec::new();
        let mut poses = Vec::new();
        for (ranked, candidate) in ranked
            .map(|candidate| (true, candidate))
            .chain(best.map(|candidate| (false, candidate)))
        {
            let [x, y, z] = candidate.pose.translation.map(f64::from);
            let [w, qx, qy, qz] = candidate.pose.orientation.map(f64::from);
            let mut replay = || -> Result<_, EvalError> {
                let pose = Pose {
                    translation: translation_origin + Vec3::new(x, y, z),
                    orientation: UnitQuaternion::new_normalized(w, qx, qy, qz)?,
                    torsions: candidate
                        .pose
                        .torsions
                        .iter()
                        .map(|&angle| f64::from(angle))
                        .collect(),
                };
                self.reference.evaluate(&pose, &mut scratch)
            };
            match replay() {
                Ok(cpu) => {
                    successes += 1;
                    let expected = cpu.search_objective();
                    let actual = candidate.objective;
                    if !actual.is_finite()
                        || (actual - expected).abs() > 3e-3 + 2e-4 * expected.abs()
                    {
                        errors.push(format!(
                            "candidate {}: CUDA {actual}, CPU {expected}",
                            candidate.key.2
                        ));
                    }
                    if ranked {
                        poses.push(Replayed {
                            objective: actual,
                            key: candidate.key,
                            heavy: self
                                .heavy
                                .iter()
                                .map(|&i| scratch.coordinates()[i])
                                .collect(),
                        });
                    }
                }
                Err(error) => errors.push(format!("candidate {}: {error}", candidate.key.2)),
            }
        }
        if !errors.is_empty() {
            row.reject("CPU FP64 replay failed");
        }
        match cluster_top_k(&poses, &self.cluster) {
            Ok(selected) => {
                if let Err(error) =
                    row.measure_rmsd(selected.iter().map(|p| &p.heavy), self.crystal)
                {
                    row.reject(error);
                }
            }
            Err(error) => row.reject(error),
        }
        (successes, errors)
    }
}

#[derive(Default)]
struct PilotRow {
    work: ResidentCsaWork,
    state: String,
    failed: bool,
    rmsd: Vec<f64>,
    remaining_verified: bool,
    controller_ms: [f64; 2],
}

impl PilotRow {
    fn known(&self) -> Option<u64> {
        self.work
            .joint_evaluations
            .checked_add(self.work.energy_only_evaluations)?
            .checked_add(self.work.other_evaluations)
    }

    fn audit(&self) -> bool {
        self.remaining_verified
            && self
                .known()
                .and_then(|n| n.checked_add(self.work.unresolved))
                .and_then(|n| n.checked_add(self.work.remaining))
                == Some(CAP as u64)
    }

    fn reject(&mut self, error: impl std::fmt::Display) {
        self.failed = true;
        write!(self.state, "; {error}").unwrap();
    }

    fn measure_rmsd(
        &mut self,
        coords: impl Iterator<Item = impl AsRef<[Vec3]>>,
        crystal: &[Vec3],
    ) -> Result<(), RmsdError> {
        self.rmsd = coords
            .map(|pose| direct_rmsd(pose.as_ref(), crystal))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    fn timing_eligible(&self) -> bool {
        !self.failed
            && !self.rmsd.is_empty()
            && !self.work.indeterminate
            && self.work.unresolved == 0
            && self.work.other_evaluations == 0
            && self.audit()
            && self.known() == Some(CAP as u64)
    }

    fn emit(&self, seed: u64, arm: &str, digest: &str) {
        let output_replay = if arm == "host-mc" {
            self.work.energy_only_evaluations
        } else {
            0
        };
        let search_value_only = self.work.energy_only_evaluations - output_replay;
        let top1 = self.rmsd.first().copied();
        let top9 = self.rmsd.iter().take(MODES).copied().min_by(f64::total_cmp);
        println!(
            "s0_population_pilot\t{seed}\t{arm}\t{digest}\t{}\t{search_value_only}\t{output_replay}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{:?}\t{:?}\t{}\t{}\t{:?}",
            self.work.joint_evaluations,
            self.work.other_evaluations, self.remaining_verified.then_some(self.work.remaining), self.work.unresolved,
            self.work.indeterminate, self.failed, self.rmsd.len(), top1, top9,
            !self.failed && top1.is_some_and(|rmsd| rmsd <= 2.0),
            !self.failed && top9.is_some_and(|rmsd| rmsd <= 2.0),
            self.state,
        );
    }
}

#[test]
#[ignore = "requires authorized CUDA hardware and resident S0 CSA and LGA PTX"]
fn live_ferrum_s0_matched_cap_host_mc_and_resident_population() {
    let session_start = Instant::now();
    let session = CudaSession::new(0).unwrap();
    let session_ms = session_start.elapsed().as_secs_f64() * 1000.0;
    let load = |name| fd_chem::load_prepared_molecule(&Path::new(FIXTURE).join(name)).unwrap();
    let ligand = load("ligand.fdmol");
    let physical = PreparedFerrum::new(&load("receptor.fdmol"), &ligand).unwrap();
    let kin = ligand.to_kinematics().unwrap();
    assert!(!kin.joints().is_empty());
    let heavy = &physical.ligand_atom_indices;
    let crystal = crystal(&ligand, heavy);
    let bounds = load_box_json(&format!("{FIXTURE}/box.json")).unwrap();
    let reference = physical
        .pose_evaluator_s0(&ligand)
        .unwrap()
        .with_search_box(bounds)
        .unwrap();
    let identity = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16).unwrap();
    let csa = CsaConfig {
        bank_size: STARTS,
        rounds: CAP,
        seeds_per_round: 2,
        children_per_seed: 2,
        ..Default::default()
    };
    println!("s0_population_pilot_plan\t1stp\tcap={CAP}\tjoint_local_cap={LOCAL}\tstarts={STARTS}\tseeds={SEEDS:?}\tlga_rate={LGA_RATE}\tptx={}", fd_cuda::grid_ptx_sha256());
    println!("s0_population_pilot_columns\tseed\tarm\tcohort_sha256\tjoint_attempts\tsearch_value_only\toutput_replay\tother\tremaining\tunresolved\tindeterminate\tfailed\tmodes\ttop1_rmsd\ttop9_rmsd\ttop1_success\ttop9_success\tstate");
    println!("s0_population_pilot_timing_scope\tshared_session_init_ms={session_ms}\tcontroller_boundaries_ms_since=post_shared_fixture_setup\tshared_context_and_lazy_ptx_cache=true\tarm_order=rotating_by_seed\twarmup=none\tnative_cpu_replay_and_final_selection=excluded");
    let epoch = Instant::now();
    let mut audit_failures = Vec::new();
    let mut exact_triplets = 0;
    let mut cpu_replayed = [0; 3];
    let mut parity_failures = Vec::new();
    let mut successful = [[0; 2]; 3];
    for (first_arm, seed) in SEEDS.into_iter().enumerate() {
        let mut config = base_search_config(
            SearchBoxBounds::new(bounds.center, bounds.size).unwrap(),
            seed,
            identity,
            STARTS,
            CAP,
            MODES,
        );
        // A deterministic inner-box cohort limits initialization loss in this small-cap pilot.
        let inner = SearchBoxBounds::new(bounds.center, bounds.size * 0.4).unwrap();
        let starts = HaltonPoseSampler::scrambled(inner, kin.joints().len(), seed)
            .unwrap()
            .poses(1, STARTS)
            .unwrap();
        config.initial_poses = Some(starts.clone());
        config.max_init_retries_per_chain = 0;
        config.max_total_evaluations = Some(CAP);
        configure_local_opt(&mut config, OptimizerVariant::Opt00Bfgs, LOCAL);
        let local_opt = cuda_opt_options(&config.local_opt, LOCAL).unwrap();
        config.local_opt.max_evaluations += 1;
        let origin = kin.pivot_ref();
        let offset_starts: Vec<_> = starts
            .into_iter()
            .map(|mut pose| {
                pose.translation = pose.translation - origin;
                pose
            })
            .collect();
        let start_bits: Vec<_> = offset_starts
            .iter()
            .flat_map(|p| {
                [
                    p.translation.x,
                    p.translation.y,
                    p.translation.z,
                    p.orientation.w(),
                    p.orientation.x(),
                    p.orientation.y(),
                    p.orientation.z(),
                ]
                .into_iter()
                .chain(p.torsions.iter().copied())
                .flat_map(f64::to_le_bytes)
            })
            .collect();
        let digest = sha256_hex(&start_bits);
        let xyz = |v: Vec3| [v.x, v.y, v.z];
        let csa_options = ResidentCsaOptions {
            task_id: seed,
            attempt_id: 0,
            seed,
            ligand_identity_hash: identity,
            local_opt,
            total_evaluations: CAP as u64,
            max_device_bytes: 32 << 20,
            chunk_rounds: 8,
            search_min: xyz(config.search_box.min_corner()),
            search_max: xyz(config.search_box.max_corner()),
            feasibility_tolerance: config.search_box.feasibility_tolerance_angstrom,
            rounds: csa.rounds,
            initial_cutoff: csa.initial_cutoff_angstrom,
            cutoff_for_round: &|round| csa.cutoff_for_round(round),
            seeds_per_round: csa.seeds_per_round,
            children_per_seed: csa.children_per_seed,
            parent_selection: ResidentCsaParentSelection::LowestEnergyUnused,
            mutation_weight: csa.operator_weights.mutation,
            crossover_weight: csa.operator_weights.crossover,
            translation_probability: config.mutation_probs.translation,
            rotation_probability: config.mutation_probs.rotation,
            torsion_probability: config.mutation_probs.torsion,
            translation_step_angstrom: config.translation_step_angstrom,
            rotation_step_rad: config.rotation_step_rad,
            torsion_step_rad: config.torsion_step_rad,
        };
        let request = S0Opt00BatchRequest {
            receptor: &physical.receptor,
            ligand: &physical.ligand,
            pairs: &physical.intra_pairs,
            heavy_atoms: heavy,
            kinematics: &kin,
            poses: &offset_starts,
            search_box: Some(bounds),
            options: local_opt,
        };
        let lga = LgaConfig {
            population_size: STARTS,
            generations: CAP,
            local_search_rate: LGA_RATE,
            ..Default::default()
        };
        let native = NativeReplay {
            reference: &reference,
            heavy,
            crystal: &crystal,
            cluster: ClusteringConfig {
                rmsd_cutoff: config.archive_rmsd_cutoff,
                max_modes: config.num_modes,
                energy_window: config.energy_window,
                metric: config.rmsd_metric.clone(),
            },
        };
        let lga_options = ResidentLgaOptions {
            task_id: seed,
            attempt_id: 0,
            seed,
            ligand_identity_hash: identity,
            local_opt,
            total_evaluations: CAP as u64,
            max_device_bytes: csa_options.max_device_bytes,
            chunk_rounds: csa_options.chunk_rounds,
            search_min: csa_options.search_min,
            search_max: csa_options.search_max,
            feasibility_tolerance: csa_options.feasibility_tolerance,
            population_size: lga.population_size,
            generations: lga.generations,
            tournament_size: lga.tournament_size,
            crossover_rate: lga.crossover_rate,
            mutation_rate: lga.mutation_rate,
            local_search_rate: lga.local_search_rate,
            elite_count: lga.elite_count,
            translation_sigma_angstrom: lga.translation_sigma_angstrom,
            rotation_sigma_rad: lga.rotation_sigma_rad,
            torsion_sigma_rad: lga.torsion_sigma_rad,
            archive_capacity: config.archive_capacity,
            rmsd_cutoff: config.archive_rmsd_cutoff,
            energy_window: config.energy_window,
        };
        let mut rows: [PilotRow; 3] = std::array::from_fn(|_| PilotRow::default());
        for arm in (first_arm..first_arm + ARMS.len()).map(|i| i % ARMS.len()) {
            let row = &mut rows[arm];
            row.controller_ms[0] = epoch.elapsed().as_secs_f64() * 1000.0;
            if arm == 0 {
                let evaluator = Evaluator {
                    session: &session,
                    physical: &physical,
                    kinematics: &kin,
                    bounds,
                    failure: RefCell::new(None),
                };
                let result = run_mc_search_batch_counted(&evaluator, &[config.clone()], None);
                row.controller_ms[1] = epoch.elapsed().as_secs_f64() * 1000.0;
                let receipt = match result {
                    Ok(result) => match result.as_slice() {
                        [result] => {
                            row.state = format!("{:?}", result.result.stop_reason);
                            if let Err(error) = row.measure_rmsd(
                                result
                                    .result
                                    .candidates
                                    .iter()
                                    .map(|pose| &pose.heavy_coords),
                                &crystal,
                            ) {
                                row.reject(error);
                            }
                            Some((result.work, 0, false))
                        }
                        _ => {
                            row.reject("unexpected MC result count");
                            None
                        }
                    },
                    Err(error) => {
                        row.failed = true;
                        row.state = format!(
                            "{}; CUDA error {:?}",
                            error.error,
                            evaluator.failure.borrow()
                        );
                        match (
                            error.task_work.as_slice(),
                            error.task_unresolved_evaluations.as_slice(),
                            error.task_indeterminate_evaluations.as_slice(),
                        ) {
                            ([work], [unresolved], [indeterminate]) => {
                                Some((*work, *unresolved, *indeterminate))
                            }
                            _ => {
                                row.reject("unexpected MC failure receipt count");
                                None
                            }
                        }
                    }
                };
                if let Some((work, unresolved, indeterminate)) = receipt {
                    row.work.joint_evaluations = work.joint_evaluations as u64;
                    row.work.energy_only_evaluations = work.energy_only_evaluations as u64;
                    row.work.other_evaluations = work.other_evaluations as u64;
                    row.work.unresolved = unresolved as u64;
                    row.work.indeterminate = indeterminate;
                    if let Some(remaining) = row
                        .known()
                        .and_then(|known| (CAP as u64).checked_sub(known))
                        .and_then(|remaining| remaining.checked_sub(row.work.unresolved))
                    {
                        row.work.remaining = remaining;
                        row.remaining_verified = true;
                    }
                }
            } else {
                let mut observe = |row: &mut PilotRow,
                                   work,
                                   state,
                                   ranked: Vec<ResidentCandidate<'_>>,
                                   best,
                                   origin| {
                    row.work = work;
                    row.state = state;
                    let (count, errors) = native.candidates(ranked.into_iter(), best, origin, row);
                    cpu_replayed[arm] += count;
                    parity_failures.extend(
                        errors
                            .into_iter()
                            .map(|error| format!("seed {seed} {} {error}", ARMS[arm])),
                    );
                };
                let failure = if arm == 1 {
                    let result = run_resident_s0_csa(&session, &request, &csa_options, None);
                    row.controller_ms[1] = epoch.elapsed().as_secs_f64() * 1000.0;
                    match result {
                        Ok(result) => {
                            let search = result.search;
                            observe(
                                row,
                                search.work,
                                format!("{:?}", search.stop),
                                search.bank.iter().map(Into::into).collect(),
                                search.best.as_ref().map(Into::into),
                                result.translation_origin,
                            );
                            None
                        }
                        Err(error) => Some((error.work, error.to_string())),
                    }
                } else {
                    let result = run_resident_s0_lga(&session, &request, &lga_options, None);
                    row.controller_ms[1] = epoch.elapsed().as_secs_f64() * 1000.0;
                    match result {
                        Ok(result) => {
                            let search = result.search;
                            observe(
                                row,
                                search.work,
                                format!("{:?}", search.stop),
                                search.archive.iter().map(Into::into).collect(),
                                search.best.as_ref().map(Into::into),
                                result.translation_origin,
                            );
                            None
                        }
                        Err(error) => Some((error.work, error.to_string())),
                    }
                };
                row.remaining_verified = true;
                if let Some((work, error)) = failure {
                    row.work = work;
                    row.reject(error);
                }
            }
        }
        for (index, (row, label)) in rows.iter_mut().zip(ARMS).enumerate() {
            if !row.audit() || (label == "resident-csa" && row.work.energy_only_evaluations != 0) {
                row.reject("work ledger does not settle against cap or expected routes");
                audit_failures.push(format!("seed {seed} {label}: {:?}", row.work));
            }
            row.emit(seed, label, &digest);
            if !row.failed {
                successful[index][0] +=
                    usize::from(row.rmsd.first().is_some_and(|&rmsd| rmsd <= 2.0));
                successful[index][1] +=
                    usize::from(row.rmsd.iter().take(MODES).any(|&rmsd| rmsd <= 2.0));
            }
        }
        if rows.iter().all(PilotRow::timing_eligible) {
            exact_triplets += 1;
            println!(
                "s0_population_pilot_exact_triplet_ms\t{seed}\thost_mc_start={}\thost_mc_end={}\tresident_csa_start={}\tresident_csa_end={}\tresident_lga_start={}\tresident_lga_end={}",
                rows[0].controller_ms[0], rows[0].controller_ms[1],
                rows[1].controller_ms[0], rows[1].controller_ms[1],
                rows[2].controller_ms[0], rows[2].controller_ms[1]
            );
        }
    }
    println!("s0_population_pilot_quality_counts\thost_mc={:?}\tresident_csa={:?}\tresident_lga={:?}\tdenominator_per_arm={}\texact_triplets={exact_triplets}\tcpu_replays={cpu_replayed:?}",
        successful[0], successful[1], successful[2], SEEDS.len());
    assert!(
        cpu_replayed[1..].iter().all(|&count| count > 0),
        "the pilot emitted no native poses for replay"
    );
    assert!(
        parity_failures.is_empty() && audit_failures.is_empty(),
        "parity={parity_failures:#?}, accounting={audit_failures:#?}"
    );
}
