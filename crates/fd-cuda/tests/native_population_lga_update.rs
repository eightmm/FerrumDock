#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_lga.rs"]
mod population_lga;
#[path = "../../../device/fd-cuda-kernels/src/population_lga_update.rs"]
mod population_lga_update;

use std::cell::RefCell;

use fd_core::{EvalError, Pose, Vec3};
use fd_optim::lga::{run_lga_search_counted, LgaConfig};
use fd_optim::mc_search::{
    derive_stream_rng, CandidatePose, CountedLocalOptResult, LocalOptConfig, LocalOptOutcome,
    LocalOptWork, LocalTermination, PopulationDiversity, PopulationMode, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchBoxBounds, SearchConfig, SearchError,
    SearchStopReason,
};
use fd_optim::rmsd::{cluster_top_k, direct_rmsd, ClusteringConfig, RmsdMetric};
use population_lga_update::{
    order_population, replace_generation, select_feasible_archive, LgaArchivePolicy, LgaCandidate,
    LgaGeneration, LgaGenerationUpdate, LgaScoredRow, LgaSearchRecords, LgaUpdateError,
};

const EMPTY: LgaCandidate = LgaCandidate {
    scored: LgaScoredRow {
        row: 0,
        objective: 0.0,
        feasible: false,
    },
    slot: 0,
    generation: 0,
    id: 0,
};

fn scored(row: u32, objective: f64, feasible: bool) -> LgaScoredRow {
    LgaScoredRow {
        row,
        objective,
        feasible,
    }
}

fn candidate(row: u32, objective: f64, feasible: bool, slot: usize, id: u64) -> LgaCandidate {
    LgaCandidate {
        scored: scored(row, objective, feasible),
        generation: 0,
        slot,
        id,
    }
}

#[test]
fn order_and_replacement_preserve_identity_and_distinguish_unattempted_slots() {
    let mut mixed = [
        candidate(1, -10.0, false, 0, 1),
        candidate(2, -0.0, true, 1, 2),
        candidate(3, 0.0, true, 0, 7),
        candidate(4, 0.0, true, 0, 3),
    ];
    order_population(&mut mixed).unwrap();
    assert_eq!(mixed.map(|c| c.id), [3, 7, 2, 1]);

    let parents = &mixed[..2];
    let generation = LgaGeneration {
        index: 2,
        elite_count: 1,
        next_candidate_id: 8,
    };
    let mut buffer = [EMPTY; 6];
    let mut observed = Vec::new();
    let result = replace_generation(
        generation,
        parents,
        &[
            None,
            Some(scored(8, 9.0, true)),
            Some(scored(9, -20.0, false)),
            None,
        ],
        &mut buffer,
        |c| {
            observed.push(c);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        result,
        LgaGenerationUpdate {
            population_len: 5,
            next_candidate_id: 10
        }
    );
    assert_eq!(
        observed
            .iter()
            .map(|c| (c.slot, c.generation, c.id))
            .collect::<Vec<_>>(),
        [(2, 2, 8), (3, 2, 9)]
    );
    assert_eq!(
        buffer.map(|c| (c.slot, c.generation, c.id, c.scored.row)),
        [
            (parents[0].slot, 0, 3, 4), // Elite keeps its original slot.
            (1, 0, 7, 3),               // A failed attempted slot uses its ranked parent.
            (2, 2, 8, 8),               // Fresh feasible child replaces even a better parent.
            (3, 0, 3, 4),               // Infeasible attempt wraps by child ordinal.
            (4, 0, 7, 3),               // Failed attempted underfill also wraps.
            (0, 0, 0, 0),               // Unattempted slot has no old parent.
        ]
    );
    let mut partial = [EMPTY; 6];
    let retained = replace_generation(generation, parents, &[], &mut partial, |_| {
        panic!("a zero-work tail has no scored candidate")
    })
    .unwrap();
    assert_eq!(retained.population_len, 2);
    assert_eq!(partial[0], parents[0]);
    assert_eq!(
        partial[1],
        LgaCandidate {
            slot: 1,
            ..parents[1]
        }
    );
    assert_eq!(partial[2], EMPTY);

    let underfilled_elites = LgaGeneration {
        elite_count: 4,
        ..generation
    };
    let admitted = replace_generation(
        underfilled_elites,
        parents,
        &[Some(scored(9, 1.0, true))],
        &mut partial,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(admitted.population_len, 3);
    assert_eq!(partial[2].slot, parents.len());
}

#[test]
fn generation_checks_metadata_before_observations_or_buffer_writes() {
    let parent = candidate(0, 1.0, true, 0, 1);
    let generation = LgaGeneration {
        index: 1,
        elite_count: 0,
        next_candidate_id: 2,
    };
    let mut output = [EMPTY; 2];
    let no_observation = |_| panic!("invalid admission observed a candidate");
    assert_eq!(
        replace_generation(
            generation,
            &[parent],
            &[Some(scored(1, f64::NAN, true))],
            &mut output,
            no_observation
        ),
        Err(LgaUpdateError::InvalidCandidate)
    );
    assert_eq!(
        replace_generation(
            generation,
            &[LgaCandidate { id: 2, ..parent }],
            &[],
            &mut output,
            no_observation
        ),
        Err(LgaUpdateError::InvalidCandidate)
    );
    assert_eq!(
        replace_generation(
            LgaGeneration {
                next_candidate_id: u64::MAX,
                ..generation
            },
            &[parent],
            &[Some(scored(1, 0.0, true))],
            &mut output,
            no_observation
        ),
        Err(LgaUpdateError::CandidateIdOverflow)
    );
    assert_eq!(
        replace_generation(
            generation,
            &[parent, candidate(1, -1.0, true, 1, 1)],
            &[],
            &mut output,
            no_observation
        ),
        Err(LgaUpdateError::Population)
    );
    assert_eq!(output, [EMPTY; 2]);
}

#[test]
fn archive_prunes_each_insertion_and_keeps_exact_boundaries() {
    let rows = [
        candidate(0, 3.0, true, 0, 1),
        candidate(1, 4.0, true, 1, 2),
        candidate(2, 5.0, true, 2, 3),
        candidate(3, 0.0, true, 3, 4),
        candidate(4, -4.0, false, 4, 5),
    ];
    let coords = [0.0, 0.25, 2.25, 1.0, 9.0];
    let distance = |left: u32, right: u32| {
        direct_rmsd(
            &[Vec3::new(coords[left as usize], 0.0, 0.0)],
            &[Vec3::new(coords[right as usize], 0.0, 0.0)],
        )
        .ok()
    };
    let policy = LgaArchivePolicy {
        rmsd_cutoff: 1.0,
        energy_window: Some(3.0),
    };
    let mut archive = [EMPTY; 2];
    let mut scratch = [EMPTY; 3];
    let mut records = LgaSearchRecords::new(&mut archive, &mut scratch, 0, None, policy).unwrap();
    for row in &rows[..2] {
        records.observe(*row, distance).unwrap();
    }
    assert_eq!(records.archive(), &rows[..2], "no early diversity pruning");
    records.observe(rows[2], distance).unwrap();
    assert_eq!(records.archive(), [rows[0], rows[2]]);
    let fail = |_, _| Some(f64::INFINITY);
    assert_eq!(
        records.observe(rows[3], fail),
        Err(LgaUpdateError::Distance)
    );
    assert_eq!(records.archive(), [rows[0], rows[2]]);
    assert_eq!(records.best(), Some(rows[0]));
    records.observe(rows[3], distance).unwrap();
    assert_eq!(records.archive(), [rows[3], rows[0]]);
    records
        .observe(rows[4], |_, _| {
            panic!("infeasible row entered RMSD archive")
        })
        .unwrap();
    assert_eq!(records.best(), Some(rows[4]));
    assert_eq!(records.archive(), [rows[3], rows[0]]);
    let zero_policy = LgaArchivePolicy {
        rmsd_cutoff: 0.0,
        energy_window: None,
    };
    let mut equal = [rows[0], rows[0]];
    assert_eq!(
        select_feasible_archive(&mut equal, 2, zero_policy, distance),
        Ok(2)
    );
    assert!(LgaSearchRecords::new(&mut [EMPTY; 2], &mut [EMPTY; 2], 0, None, policy).is_err());
    let mut resumed_archive = [rows[3], rows[0]];
    let mut resumed_scratch = [EMPTY; 3];
    assert!(matches!(
        LgaSearchRecords::new(
            &mut resumed_archive,
            &mut resumed_scratch,
            2,
            Some(rows[0]),
            policy
        ),
        Err(LgaUpdateError::InvalidCandidate)
    ));
    let resumed = LgaSearchRecords::new(
        &mut resumed_archive,
        &mut resumed_scratch,
        2,
        Some(rows[4]),
        policy,
    )
    .unwrap();
    assert_eq!(resumed.best(), Some(rows[4]));
    assert_eq!(resumed.archive(), [rows[3], rows[0]]);
}

type Identity = (usize, usize, u64, u32);

fn stored_id(c: &LgaCandidate) -> Identity {
    (c.slot, c.generation, c.id, c.scored.row)
}

fn cpu_id(c: &CandidatePose) -> Identity {
    (
        c.chain_id,
        c.proposal_index,
        c.candidate_id,
        c.pose.translation.x as u32,
    )
}

const BATCHES: [&[Option<u32>]; 5] = [
    &[Some(0), None, Some(1), Some(2), None, None],
    &[None, Some(3), Some(4), None],
    &[Some(5), Some(6), Some(7), Some(8)],
    &[Some(9), None],
    &[Some(10)],
];

const DATA: [(f64, f64); 11] = [
    (0.0, 0.0),
    (-5.0, 9.0),
    (-0.0, 0.25),
    (0.5, 2.0),
    (-8.0, 8.0),
    (0.0, 0.95),
    (1.25, 1.0),
    (2.0, 2.75),
    (-2.0, -2.0),
    (0.0, -0.7),
    (1.0, 2.5),
];

fn marker(row: u32) -> Pose {
    Pose {
        translation: Vec3::new(f64::from(row), 0.0, 0.0),
        ..Pose::identity(0)
    }
}

fn coords(row: u32) -> [Vec3; 1] {
    [Vec3::new(DATA[row as usize].1, 0.0, 0.0)]
}

fn captured_score(row: u32, bounds: &SearchBoxBounds) -> LgaScoredRow {
    scored(
        row,
        DATA[row as usize].0,
        bounds.max_violation(&coords(row)) <= bounds.feasibility_tolerance_angstrom,
    )
}

#[derive(Default)]
struct ScriptedEvaluator {
    starts: RefCell<Vec<Vec<Pose>>>,
    retained: RefCell<Vec<Vec<Identity>>>,
}

impl PoseSearchEvaluator for ScriptedEvaluator {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn population_diversity(&self) -> Option<&dyn PopulationDiversity> {
        Some(self)
    }

    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        panic!("rate-one experiment uses counted local receipts")
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        _: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let mut seen = self.starts.borrow_mut();
        let script = BATCHES[seen.len()];
        assert_eq!(starts.len(), script.len());
        assert!(budgets.iter().all(|&n| n >= 1));
        seen.push(starts.to_vec());
        Ok(script
            .iter()
            .map(|row| {
                let result = row
                    .map(|row| LocalOptOutcome {
                        pose: marker(row),
                        energy: PoseEnergy {
                            search_objective: DATA[row as usize].0,
                            ..PoseEnergy::default()
                        },
                        atom_coords: coords(row).to_vec(),
                        gradient_norm: 0.0,
                        iterations: 0,
                        evaluations: 1,
                        termination: LocalTermination::GradientConverged,
                    })
                    .ok_or(SearchError::Evaluation(EvalError::SingularGeometry(
                        "scripted failure",
                    )));
                CountedLocalOptResult::complete(result, LocalOptWork::joint(1))
            })
            .collect())
    }
}

impl PopulationDiversity for ScriptedEvaluator {
    fn select(
        &self,
        mode: PopulationMode,
        poses: &[&CandidatePose],
        initial: usize,
        capacity: usize,
        rmsd_cutoff: f64,
    ) -> Result<Vec<Option<usize>>, SearchError> {
        assert!(matches!(mode, PopulationMode::OrderedArchive));
        assert_eq!(initial, 0);
        let offered: Vec<_> = poses.iter().map(|p| (*p).clone()).collect();
        let chosen = cluster_top_k(
            &offered,
            &ClusteringConfig {
                rmsd_cutoff,
                max_modes: capacity,
                energy_window: None,
                metric: RmsdMetric::DirectAtomOrder,
            },
        )?;
        let kept: Vec<_> = chosen.iter().map(cpu_id).collect();
        let decisions = poses
            .iter()
            .map(|p| kept.iter().position(|id| *id == cpu_id(p)))
            .collect();
        self.retained.borrow_mut().push(kept);
        Ok(decisions)
    }
}

#[test]
fn paired_counted_cpu_lga_matches_generation_start_trace_and_every_archive_prune() {
    let evaluator = ScriptedEvaluator::default();
    let mut search =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap());
    let config = LgaConfig {
        population_size: 6,
        generations: 4,
        local_search_rate: 1.0,
        mutation_rate: 0.0,
        crossover_rate: 0.0,
        ..LgaConfig::default()
    };
    search.max_init_retries_per_chain = 0;
    search.initial_poses = Some((0..6).map(marker).collect());
    search.max_total_evaluations = Some(17);
    search.local_opt.max_evaluations = 2;
    search.archive_capacity = 3;
    search.num_modes = 2;
    search.archive_rmsd_cutoff = 1.0;
    search.energy_window = Some(3.0);
    let executed = run_lga_search_counted(&evaluator, &search, &config, None).unwrap();
    let cpu = executed.result;
    assert_eq!(executed.work, LocalOptWork::joint(17));
    assert_eq!(cpu.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
    assert_eq!(cpu.accounting.chains_initialized, 2);
    let starts = evaluator.starts.into_inner();
    assert_eq!(starts.len(), BATCHES.len());

    let mut archive = [EMPTY; 3];
    let mut scratch = [EMPTY; 4];
    let policy = LgaArchivePolicy {
        rmsd_cutoff: search.archive_rmsd_cutoff,
        energy_window: search.energy_window,
    };
    let mut records = LgaSearchRecords::new(&mut archive, &mut scratch, 0, None, policy).unwrap();
    let mut device_retained = Vec::new();
    let mut observe = |candidate: LgaCandidate| {
        let prune = records.archive().len() == search.archive_capacity && candidate.scored.feasible;
        records.observe(candidate, |a, b| direct_rmsd(&coords(a), &coords(b)).ok())?;
        if prune {
            device_retained.push(records.archive().iter().map(stored_id).collect::<Vec<_>>());
        }
        Ok(())
    };
    let mut next_id = 1;
    let mut parents = Vec::new();
    for (slot, &row) in BATCHES[0].iter().enumerate() {
        if let Some(row) = row {
            let candidate = LgaCandidate {
                scored: captured_score(row, &search.search_box),
                slot,
                generation: 0,
                id: next_id,
            };
            observe(candidate).unwrap();
            next_id += 1;
            if candidate.scored.feasible {
                parents.push(candidate);
            }
        }
    }
    let mut output = [EMPTY; 6];
    for (generation, script) in BATCHES.iter().enumerate().skip(1) {
        order_population(&mut parents).unwrap();
        let elites = config.elite_count.min(parents.len());
        for (ordinal, issued) in starts[generation].iter().enumerate() {
            let mut rng = derive_stream_rng(
                search.seed,
                search.ligand_identity_hash ^ 0x16A0_0000_0000_0001,
                elites + ordinal,
                RngPhase::MoveSelection,
                generation,
                0,
            );
            let parent = population_lga::tournament(
                parents.len(),
                config.tournament_size,
                || rng.next_u64(),
                |a, b| a.cmp(&b),
            )
            .unwrap();
            assert_eq!(
                *issued,
                marker(parents[parent].scored.row),
                "generation {generation}, ordinal {ordinal}"
            );
        }
        let children: Vec<_> = script
            .iter()
            .map(|row| row.map(|row| captured_score(row, &search.search_box)))
            .collect();
        let result = replace_generation(
            LgaGeneration {
                index: generation,
                elite_count: config.elite_count,
                next_candidate_id: next_id,
            },
            &parents,
            &children,
            &mut output,
            &mut observe,
        )
        .unwrap();
        parents = output[..result.population_len].to_vec();
        next_id = result.next_candidate_id;
    }
    let mut archived = records.archive().to_vec();
    let kept = select_feasible_archive(&mut archived, search.num_modes, policy, |a, b| {
        direct_rmsd(&coords(a), &coords(b)).ok()
    })
    .unwrap();
    device_retained.push(archived[..kept].iter().map(stored_id).collect());
    assert_eq!(device_retained, evaluator.retained.into_inner());
    assert_eq!(
        archived[..kept].iter().map(stored_id).collect::<Vec<_>>(),
        cpu.candidates.iter().map(cpu_id).collect::<Vec<_>>()
    );
    let device_best = records.best().unwrap();
    let cpu_best = cpu.best_search_pose.unwrap();
    assert!(!device_best.scored.feasible);
    assert_eq!(stored_id(&device_best), cpu_id(&cpu_best));
    assert_eq!(
        device_best.scored.objective.to_bits(),
        cpu_best.energy.search_objective.to_bits()
    );
}
