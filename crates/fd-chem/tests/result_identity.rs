use fd_chem::molecule::PreparedSnapshot;
use fd_chem::result_identity::*;
use fd_chem::{prepare_molecule, BondSource, HydrogenPolicy};
use fd_core::{ScoreDirection, ScoreUnit, Vec3};
use fd_scoring::SearchBox;
use std::collections::BTreeMap;

const FRAME: &str = "수용체/α";
const BUDGET: SnapshotBudget = SnapshotBudget {
    source_bytes: 4_096,
    bonded_exclusions: 100,
};
const MANIFEST: &str = "schema_version fdmol-v1
molecule_id example
role ligand
coordinate_unit angstrom
charge_unit elementary_charge
preparation_tool fixture
preparation_version 1
preparation_options none
typing_policy vina-xs-bb64e5e-v1
hydrogen_policy explicit-all
bond_source authoritative-graph
pdbqt original.pdbqt
";
const LIGAND_GRAPH: &str = "atom 1 isotope=13
atom 2 formal_charge=1
atom 3 retained_parent=2
bond 1 2 single aromatic=false rotatable=false
bond 2 3 single aromatic=false rotatable=false
";

fn atom(serial: u32, name: &str, charge: &str, ad_type: &str) -> String {
    format!(
        "ATOM  {serial:>5} {name:4} LIG A   1    {:>8}{:>8}{:>8}              {charge:>8} {ad_type}\n",
        "0.000", "1.000", "2.000"
    )
}

fn snapshot(manifest: &str, pdbqt: &str) -> PreparedSnapshot {
    PreparedSnapshot {
        molecule: prepare_molecule(manifest, pdbqt).unwrap(),
        manifest_bytes: manifest.as_bytes().to_vec(),
        pdbqt_bytes: pdbqt.as_bytes().to_vec(),
    }
}

fn ligand_pdbqt() -> String {
    format!(
        "ROOT\n{}{}{}ENDROOT\nTORSDOF 0\n",
        atom(1, "C1", "0.125", "C"),
        atom(2, "N2", "0.625", "N"),
        atom(3, "H3", "0.250", "HD")
    )
}

fn ligand() -> PreparedSnapshot {
    snapshot(&format!("{MANIFEST}{LIGAND_GRAPH}"), &ligand_pdbqt())
}

fn receptor() -> PreparedSnapshot {
    snapshot(
        &MANIFEST.replace("role ligand", "role receptor"),
        &atom(1, "O1", "-0.500", "OA"),
    )
}

fn ligand_coordinates() -> [Vec3; 3] {
    [
        Vec3::new(0.0, f64::from(0.1_f32), 0.5),
        Vec3::new(-2.0, 4.0, 8.0),
        Vec3::new(1.0, -1.0, f64::from(f32::from_bits(1))),
    ]
}

fn task_key() -> TaskKey<'static> {
    TaskKey {
        run: "실험/α",
        ordinal: 17,
    }
}

fn pose_key(retry: u64, stage: GeometryStage) -> PoseKey<'static> {
    PoseKey {
        attempt: AttemptKey {
            task: task_key(),
            retry,
        },
        candidate: CandidateKey {
            start: 2,
            ordinal: 131,
        },
        stage,
    }
}

fn standard_request<'a>(
    receptor: &'a Conformer,
    ligand: &'a Conformer,
    parameters: &'a Digest,
    policies: &'a [(PolicyKind, Digest)],
) -> ScientificRequest<'a> {
    ScientificRequest {
        operation: Operation::Dock,
        receptor,
        ligand,
        scorer: ScorerIdentity {
            profile: "αβ",
            version: "γ",
            parameters,
        },
        objective: ScientificObjective::Grid {
            spacing_angstrom: 0.25,
        },
        search_box: Some(
            SearchBox::new(Vec3::new(-0.0, 4.0, -4.0), Vec3::new(10.0, 12.0, 14.0)).unwrap(),
        ),
        effort: RequestedEffort::Search {
            seeds: &[13, 144],
            starts_per_seed: 4,
            proposals_per_start: 250,
            local_max_evaluations: 123,
            requested_modes: 9,
        },
        policies,
    }
}

#[test]
fn canonical_cross_language_vectors() {
    let expected: BTreeMap<_, _> = include_str!("../../../fixtures/result_identity/v1.tsv")
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .collect();
    let manifest = format!("{MANIFEST}{LIGAND_GRAPH}");
    let pdbqt = ligand_pdbqt();
    let topology = |manifest: &str, pdbqt: &str| {
        PreparedIdentity::from_snapshot(&snapshot(manifest, pdbqt), BUDGET)
            .unwrap()
            .topology
    };
    let ligand = PreparedIdentity::from_snapshot(&ligand(), BUDGET).unwrap();
    let receptor = PreparedIdentity::from_snapshot(&receptor(), BUDGET).unwrap();

    let renamed_manifest = MANIFEST
        .replace("example", "renamed")
        .replace("original.pdbqt", "moved.pdbqt")
        .replace("preparation_tool fixture", "preparation_tool other")
        + &LIGAND_GRAPH
            .replace("atom 1", "atom 9")
            .replace("atom 2", "atom 8")
            .replace("atom 3", "atom 7")
            .replace("retained_parent=2", "retained_parent=8")
            .replace("bond 1 2", "bond 8 9")
            .replace("bond 2 3", "bond 7 8");
    let renamed = snapshot(
        &renamed_manifest,
        &format!(
            "REMARK source-only metadata\r\nROOT\r\n{}{}{}ENDROOT\r\nTORSDOF 0\r\n",
            atom(9, "CNEW", "0.1250", "C").replace('\n', "\r\n"),
            atom(8, "NNEW", "0.6250", "N").replace('\n', "\r\n"),
            atom(7, "HNEW", "0.2500", "HD").replace('\n', "\r\n"),
        ),
    );
    let renamed = PreparedIdentity::from_snapshot(&renamed, BUDGET).unwrap();
    assert_ne!(
        ligand.source.manifest_sha256,
        renamed.source.manifest_sha256
    );
    assert_ne!(ligand.source.pdbqt_sha256, renamed.source.pdbqt_sha256);

    let graph_rows_reordered = format!(
        "{MANIFEST}{}\n",
        LIGAND_GRAPH.lines().rev().collect::<Vec<_>>().join("\n")
    );
    let reordered =
        PreparedIdentity::from_snapshot(&snapshot(&graph_rows_reordered, &pdbqt), BUDGET).unwrap();
    assert_ne!(
        ligand.source.manifest_sha256,
        reordered.source.manifest_sha256
    );
    assert_eq!(ligand.source.pdbqt_sha256, reordered.source.pdbqt_sha256);

    let permuted = topology(
        &manifest,
        &format!(
            "ROOT\n{}{}{}ENDROOT\nTORSDOF 0\n",
            atom(2, "N2", "0.625", "N"),
            atom(1, "C1", "0.125", "C"),
            atom(3, "H3", "0.250", "HD"),
        ),
    );
    let neutral = topology(
        &manifest.replace("formal_charge=1", "formal_charge=0"),
        &pdbqt,
    );
    let unknown_formal = topology(&manifest.replace("atom 2 formal_charge=1\n", ""), &pdbqt);
    let partial = topology(&manifest, &pdbqt.replace("0.125", "0.375"));
    let united = topology(
        &manifest.replace("explicit-all", "united-nonpolar-polar-retained"),
        &pdbqt,
    );
    let deprotonated = topology(
        &format!(
            "{MANIFEST}atom 1 isotope=13\natom 2 formal_charge=0\nbond 1 2 single aromatic=false rotatable=false\n"
        ),
        &format!(
            "ROOT\n{}{}ENDROOT\nTORSDOF 0\n",
            atom(1, "C1", "0.125", "C"),
            atom(2, "N2", "-0.125", "N")
        ),
    );

    let torsional = topology(
        &manifest.replace(
            "bond 1 2 single aromatic=false rotatable=false",
            "bond 1 2 single aromatic=false rotatable=true",
        ),
        &format!(
            "ROOT\n{}ENDROOT\nBRANCH 1 2\n{}{}ENDBRANCH 1 2\nTORSDOF 1\n",
            atom(1, "C1", "0.125", "C"),
            atom(2, "N2", "0.625", "N"),
            atom(3, "H3", "0.250", "HD"),
        ),
    );

    let coords = ligand_coordinates();
    let positive = Conformer::new(&ligand.topology, FRAME, &coords).unwrap();
    let renamed_conf = Conformer::new(&renamed.topology, FRAME, &coords).unwrap();
    let mut negative_coords = coords;
    negative_coords[0].x = -0.0;
    let negative = Conformer::new(&ligand.topology, FRAME, &negative_coords).unwrap();
    let decimal = Conformer::new(
        &ligand.topology,
        FRAME,
        &[Vec3::new(0.0, 0.1, 0.5), coords[1], coords[2]],
    )
    .unwrap();
    let frame = Conformer::new(&ligand.topology, "수용체/ά", &coords).unwrap();
    let receptor_conf =
        Conformer::new(&receptor.topology, FRAME, &[Vec3::new(2.0, 4.0, 6.0)]).unwrap();
    for point in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Conformer::new(&ligand.topology, FRAME, &[Vec3::new(point, 0.0, 0.0); 3]).is_err());
    }
    assert!(Conformer::new(&ligand.topology, "", &coords).is_err());
    assert!(Conformer::new(&ligand.topology, FRAME, &coords[..2]).is_err());

    let parameters = Digest::from_bytes(b"parameters-v1");
    let policies = [
        (PolicyKind::Refinement, Digest::from_bytes(b"refine-3")),
        (PolicyKind::Objective, Digest::from_bytes(b"vina-objective")),
        (PolicyKind::Initialization, Digest::from_bytes(b"halton")),
        (PolicyKind::Search, Digest::from_bytes(b"mc")),
        (PolicyKind::Optimizer, Digest::from_bytes(b"bfgs")),
        (PolicyKind::Retention, Digest::from_bytes(b"rmsd")),
        (PolicyKind::Reporting, Digest::from_bytes(b"dock-ref")),
    ];
    let mut request = standard_request(&receptor_conf, &positive, &parameters, &policies);
    let baseline_request = request.digest().unwrap();
    let mut reordered_policies = policies.clone();
    reordered_policies.reverse();
    assert_eq!(
        baseline_request,
        standard_request(
            &receptor_conf,
            &renamed_conf,
            &parameters,
            &reordered_policies
        )
        .digest()
        .unwrap()
    );

    request.scorer.profile = "α";
    request.scorer.version = "βγ";
    let framing_request = request.digest().unwrap();
    assert_ne!(baseline_request, framing_request);

    request.objective = ScientificObjective::Direct;
    request.scorer.profile = "αβ";
    request.scorer.version = "γ";
    let direct_request = request.digest().unwrap();
    assert_ne!(baseline_request, direct_request);

    let mut request = standard_request(&receptor_conf, &positive, &parameters, &policies);
    request.effort = RequestedEffort::Search {
        seeds: &[144, 13],
        starts_per_seed: 4,
        proposals_per_start: 250,
        local_max_evaluations: 123,
        requested_modes: 9,
    };
    let seed_order_request = request.digest().unwrap();
    request.effort = RequestedEffort::Search {
        seeds: &[13, 144],
        starts_per_seed: 4,
        proposals_per_start: 251,
        local_max_evaluations: 123,
        requested_modes: 9,
    };
    let effort_request = request.digest().unwrap();
    let mut changed_policies = policies.clone();
    changed_policies[0].1 = Digest::from_bytes(b"refine-4");
    let changed_policy =
        standard_request(&receptor_conf, &positive, &parameters, &changed_policies)
            .digest()
            .unwrap();

    let task = task_key().id().unwrap();
    let initial = pose_key(0, GeometryStage::Searched);
    let retry = pose_key(1, GeometryStage::Searched);
    let refined = pose_key(0, GeometryStage::Refined(0));
    let attempt_initial = initial.attempt.id().unwrap();
    let attempt_retry = retry.attempt.id().unwrap();
    let searched_pose = initial.id().unwrap();
    let retried_pose = retry.id().unwrap();
    let refined_pose = refined.id().unwrap();

    let actual = BTreeMap::from([
        ("topology", ligand.topology.id().as_hex()),
        ("topology-renamed", renamed.topology.id().as_hex()),
        ("topology-reordered-bonds", reordered.topology.id().as_hex()),
        ("topology-permuted", permuted.id().as_hex()),
        ("topology-neutral", neutral.id().as_hex()),
        ("topology-formal-unknown", unknown_formal.id().as_hex()),
        ("topology-partial-charge", partial.id().as_hex()),
        ("topology-united-h", united.id().as_hex()),
        ("topology-torsional", torsional.id().as_hex()),
        ("topology-deprotonated", deprotonated.id().as_hex()),
        ("topology-receptor", receptor.topology.id().as_hex()),
        ("conformer-f32-widen", positive.id().as_hex()),
        ("conformer-renamed", renamed_conf.id().as_hex()),
        ("conformer-negative-zero", negative.id().as_hex()),
        ("conformer-decimal-f64", decimal.id().as_hex()),
        ("conformer-other-frame", frame.id().as_hex()),
        ("conformer-receptor", receptor_conf.id().as_hex()),
        ("request", baseline_request.as_hex()),
        ("request-framing", framing_request.as_hex()),
        ("request-direct", direct_request.as_hex()),
        ("request-seed-order", seed_order_request.as_hex()),
        ("request-effort", effort_request.as_hex()),
        ("request-policy", changed_policy.as_hex()),
        ("task", task.as_hex()),
        ("attempt", attempt_initial.as_hex()),
        ("attempt-retry", attempt_retry.as_hex()),
        ("pose", searched_pose.as_hex()),
        ("pose-retry", retried_pose.as_hex()),
        ("pose-refined", refined_pose.as_hex()),
    ]);
    assert_eq!(actual, expected);
}

#[test]
fn rejects_mutated_or_non_authoritative_snapshot() {
    let mut prepared = ligand();
    prepared.molecule.serial_to_index.insert(3, 0);
    assert!(PreparedIdentity::from_snapshot(&prepared, BUDGET).is_err());
    let mut prepared = ligand();
    prepared.molecule.atoms[2].retained_parent_serial = Some(1);
    assert!(PreparedIdentity::from_snapshot(&prepared, BUDGET).is_err());
    let mut prepared = ligand();
    prepared.molecule.atoms[0].raw.position_angstrom.x = -0.0;
    assert!(PreparedIdentity::from_snapshot(&prepared, BUDGET).is_err());
    let mut prepared = ligand();
    prepared.molecule.bonds.push(prepared.molecule.bonds[0]);
    assert!(PreparedIdentity::from_snapshot(&prepared, BUDGET).is_err());
    let mut prepared = ligand();
    prepared.molecule.provenance.hydrogen_policy = HydrogenPolicy::Unknown;
    prepared.molecule.provenance.bond_source = BondSource::Unknown;
    assert!(PreparedIdentity::from_snapshot(&prepared, BUDGET).is_err());
    assert!(prepare_molecule(
        &format!("{MANIFEST}{LIGAND_GRAPH}").replace("explicit-all", "unknown"),
        &ligand_pdbqt()
    )
    .is_err());
}

fn vina_components(reported: ScoreComponent<'_>) -> Vec<ScoreComponent<'_>> {
    let mut components: Vec<_> = [
        "intermolecular",
        "intramolecular",
        "box_penalty",
        "constraint_penalty",
        "search_objective",
        "intramolecular_reference",
    ]
    .into_iter()
    .map(|name| ScoreComponent { name, ..reported })
    .collect();
    components.extend(
        [
            "vina_effective_torsions",
            "active_torsion_count",
            "reported_torsdof",
            "rotational_weight",
            "conformational_divisor",
        ]
        .into_iter()
        .map(|name| ScoreComponent {
            name,
            unit: ScoreUnit::Dimensionless,
            ..reported
        }),
    );
    // Keep other measurements populated when only the reported score is unavailable.
    for term in &mut components {
        term.value = Availability::Known(0.0);
        term.reason = None;
    }
    components.push(reported);
    components
}

#[test]
fn local_lineage_scores_and_ranks_preserve_ownership_and_availability() {
    let receptor = PreparedIdentity::from_snapshot(&receptor(), BUDGET).unwrap();
    let ligand = PreparedIdentity::from_snapshot(&ligand(), BUDGET).unwrap();
    let receptor_conf = Conformer::new(&receptor.topology, FRAME, &[Vec3::ZERO]).unwrap();
    let ligand_conf = Conformer::new(&ligand.topology, FRAME, &ligand_coordinates()).unwrap();
    let refined_conf = Conformer::new(&ligand.topology, FRAME, &[Vec3::ZERO; 3]).unwrap();
    let wrong_frame =
        Conformer::new(&ligand.topology, "different-frame", &[Vec3::ZERO; 3]).unwrap();
    let other_receptor =
        Conformer::new(&receptor.topology, FRAME, &[Vec3::new(1.0, 0.0, 0.0)]).unwrap();
    let topologies = [receptor.topology, ligand.topology];
    let conformers = [
        receptor_conf.clone(),
        ligand_conf.clone(),
        refined_conf.clone(),
        wrong_frame.clone(),
        other_receptor.clone(),
    ];

    let searched_key = pose_key(1, GeometryStage::Searched);
    let refined_key = pose_key(1, GeometryStage::Refined(0));
    let other_candidate = PoseKey {
        candidate: CandidateKey {
            ordinal: 132,
            ..searched_key.candidate
        },
        ..refined_key
    };
    let failed_key = pose_key(0, GeometryStage::Searched);
    let attempts = [
        (failed_key.attempt, AttemptStatus::Failed),
        (searched_key.attempt, AttemptStatus::Completed),
    ];
    let task = Task {
        key: task_key(),
        operation: Operation::Dock,
        status: TaskStatus::Completed,
        receptor: Some(receptor_conf.id()),
        ligand: Some(ligand_conf.id()),
        attempts: &attempts,
    };
    let parameters = Digest::from_bytes(b"parameters");
    let evaluation_kind = EvaluationKind {
        scorer: ScorerIdentity {
            profile: "vina",
            version: "v1",
            parameters: &parameters,
        },
        mode: EvaluationMode::Direct,
        precision: Precision::Fp64,
        stage: "final",
        direction: ScoreDirection::LowerIsBetter,
        unit: ScoreUnit::KcalPerMol,
        reference_policy: "best-direct",
        reference: Availability::Known("pair-reference"),
    };
    let zero = ScoreComponent {
        name: "reported_score",
        unit: ScoreUnit::KcalPerMol,
        value: Availability::Known(-0.0),
        reason: None,
    };
    let unknown = ScoreComponent {
        value: Availability::Unknown,
        reason: Some("historical"),
        ..zero
    };
    let zero_components = vina_components(zero);
    let evaluation = Evaluation {
        kind: evaluation_kind,
        geometry: EvaluatedGeometry::Known(refined_conf.id()),
        components: &zero_components,
    };
    let better = ScoreComponent {
        value: Availability::Known(-1.0),
        ..zero
    };
    let better_components = vina_components(better);
    let better_evaluation = Evaluation {
        components: &better_components,
        ..evaluation
    };
    let searched = Pose {
        key: searched_key,
        parent: None,
        actual_receptor: receptor_conf.id(),
        geometry: ligand_conf.id(),
        evaluations: &[],
        projection: None,
    };
    let refined = Pose {
        key: refined_key,
        parent: Some(Parent::Persisted(searched_key)),
        geometry: refined_conf.id(),
        evaluations: &[evaluation],
        projection: Some(ScoreProjection {
            evaluation: 0,
            component: "reported_score",
            value: Some(-0.0),
        }),
        ..searched
    };
    let second = Pose {
        key: other_candidate,
        parent: Some(Parent::LineageOnly(PoseKey {
            stage: GeometryStage::Searched,
            ..other_candidate
        })),
        evaluations: &[better_evaluation],
        projection: None,
        ..refined
    };
    let scope = RankScope {
        key: ScopeKey {
            task: task.key,
            name: "pooled/α",
        },
        kind: ScopeKind::Pooled,
        geometry_stage: GeometryStage::Refined(0),
        comparison_group: ComparisonGroup {
            actual_receptor: receptor_conf.id(),
            ligand_topology: topologies[1].id(),
            frame: FRAME,
            evaluation: evaluation_kind,
            score_component: "reported_score",
        },
        tie_policy: TiePolicy::CandidateOrder,
    };
    let ranks = [
        Rank {
            scope: scope.key,
            pose: refined_key,
            evaluation: 0,
            rank: 2,
            producer_tie_ordinal: None,
        },
        Rank {
            scope: scope.key,
            pose: other_candidate,
            evaluation: 0,
            rank: 1,
            producer_tie_ordinal: None,
        },
    ];
    let validate = |tasks: &[Task], poses: &[Pose], scopes: &[RankScope], ranks: &[Rank]| {
        validate_chunk(&topologies, &conformers, tasks, poses, scopes, ranks)
    };

    validate(&[task], &[refined, searched, second], &[scope], &ranks).unwrap();
    validate(
        &[task],
        &[second, searched, refined],
        &[scope],
        &[ranks[1], ranks[0]],
    )
    .unwrap();
    let tie_components = vina_components(ScoreComponent {
        value: Availability::Known(0.0),
        ..zero
    });
    let tied = Pose {
        evaluations: &[Evaluation {
            components: &tie_components,
            ..evaluation
        }],
        ..second
    };
    let tied_poses = [tied, searched, refined];
    let candidate_ties = [
        Rank {
            rank: 1,
            ..ranks[0]
        },
        Rank {
            rank: 2,
            ..ranks[1]
        },
    ];
    validate(&[task], &tied_poses, &[scope], &candidate_ties).unwrap();
    assert!(validate(&[task], &tied_poses, &[scope], &ranks).is_err());

    let producer_scope = RankScope {
        tie_policy: TiePolicy::ProducerOrder,
        ..scope
    };
    let producer_ties = [
        Rank {
            producer_tie_ordinal: Some(9),
            ..ranks[0]
        },
        Rank {
            producer_tie_ordinal: Some(3),
            ..ranks[1]
        },
    ];
    validate(&[task], &tied_poses, &[producer_scope], &producer_ties).unwrap();
    // Both candidates have the same known score (including signed-zero numeric tie)
    // and this ordinal duplicates the other member's producer comparator key.
    let duplicate_tie = Rank {
        producer_tie_ordinal: Some(3),
        ..producer_ties[0]
    };
    for invalid_ties in [&ranks, &[duplicate_tie, producer_ties[1]]] {
        assert!(validate(&[task], &tied_poses, &[producer_scope], invalid_ties).is_err());
    }
    assert!(validate(&[task], &tied_poses, &[scope], &producer_ties).is_err());

    let historical = RankScope {
        kind: ScopeKind::HistoricalStart(searched_key.candidate.start),
        ..scope
    };
    validate(&[task], &tied_poses, &[historical], &[candidate_ties[1]]).unwrap();
    let other_start = RankScope {
        kind: ScopeKind::HistoricalStart(searched_key.candidate.start + 1),
        ..historical
    };
    assert!(validate(&[task], &tied_poses, &[other_start], &[candidate_ties[1]]).is_err());

    let group = scope.comparison_group;
    for comparison_group in [
        ComparisonGroup {
            actual_receptor: other_receptor.id(),
            ..group
        },
        ComparisonGroup {
            ligand_topology: topologies[0].id(),
            ..group
        },
        ComparisonGroup {
            frame: wrong_frame.id().as_hex(),
            ..group
        },
        ComparisonGroup {
            score_component: "conformational_divisor",
            ..group
        },
        ComparisonGroup {
            score_component: "absent",
            ..group
        },
        ComparisonGroup {
            evaluation: EvaluationKind {
                reference: Availability::Unknown,
                ..group.evaluation
            },
            ..group
        },
    ] {
        assert!(validate(
            &[task],
            &tied_poses,
            &[RankScope {
                comparison_group,
                ..scope
            }],
            &[]
        )
        .is_err());
    }
    let other_task_key = TaskKey {
        ordinal: task.key.ordinal + 1,
        ..task.key
    };
    let other_attempt = AttemptKey {
        task: other_task_key,
        ..searched_key.attempt
    };
    let other_task = Task {
        key: other_task_key,
        attempts: &[(other_attempt, AttemptStatus::Completed)],
        ..task
    };
    let other_pose = Pose {
        key: PoseKey {
            attempt: other_attempt,
            ..refined.key
        },
        parent: Some(Parent::LineageOnly(PoseKey {
            attempt: other_attempt,
            ..searched.key
        })),
        ..refined
    };
    let tasks = [task, other_task];
    let poses = [searched, refined, second, other_pose];
    validate(&tasks, &poses, &[scope], &ranks).unwrap();
    assert!(validate(
        &tasks,
        &poses,
        &[scope],
        &[
            Rank {
                pose: other_pose.key,
                ..ranks[0]
            },
            ranks[1]
        ],
    )
    .is_err());

    let failed_pose = Pose {
        key: failed_key,
        ..searched
    };
    assert!(validate(&[task], &[failed_pose], &[], &[]).is_err());
    assert!(validate(&[task], &[refined], &[], &[]).is_err());
    assert!(validate(&[task], &[searched, searched], &[], &[]).is_err());
    let wrong_geometry = Pose {
        geometry: wrong_frame.id(),
        ..searched
    };
    assert!(validate(&[task], &[wrong_geometry], &[], &[]).is_err());
    let wrong_receptor = Pose {
        actual_receptor: ligand_conf.id(),
        ..searched
    };
    assert!(validate(&[task], &[wrong_receptor], &[], &[]).is_err());
    assert!(validate_chunk(&topologies[..1], &conformers, &[task], &[], &[], &[]).is_err());
    let wrong_attempts = [(
        AttemptKey {
            task: TaskKey {
                ordinal: 18,
                ..task.key
            },
            retry: 0,
        },
        AttemptStatus::Completed,
    )];
    assert!(validate(
        &[Task {
            attempts: &wrong_attempts,
            ..task
        }],
        &[],
        &[],
        &[]
    )
    .is_err());

    let duplicate = [
        ranks[0],
        Rank {
            rank: 2,
            ..ranks[1]
        },
    ];
    let inverted = [
        Rank {
            rank: 1,
            ..ranks[0]
        },
        Rank {
            rank: 2,
            ..ranks[1]
        },
    ];
    for invalid_ranks in [&ranks[..1], &duplicate, &inverted] {
        assert!(validate(
            &[task],
            &[searched, refined, second],
            &[scope],
            invalid_ranks
        )
        .is_err());
    }
    for value in [Availability::Known(-2.0), Availability::NotEvaluated] {
        let mut components = better_components.clone();
        components
            .iter_mut()
            .find(|term| term.name == "intramolecular_reference")
            .unwrap()
            .value = value;
        let pose = Pose {
            evaluations: &[Evaluation {
                components: &components,
                ..better_evaluation
            }],
            ..second
        };
        assert!(validate(&[task], &[searched, refined, pose], &[scope], &ranks).is_err());
    }
    let missing_reference_scope = RankScope {
        comparison_group: ComparisonGroup {
            evaluation: EvaluationKind {
                reference: Availability::NotApplicable,
                ..evaluation_kind
            },
            ..scope.comparison_group
        },
        ..scope
    };
    assert!(validate(&[task], &[], &[missing_reference_scope], &[]).is_err());

    let other_parameters = Digest::from_bytes(b"different parameters");
    for incompatible in [
        EvaluationKind {
            precision: Precision::Fp32,
            ..evaluation_kind
        },
        EvaluationKind {
            stage: "search",
            ..evaluation_kind
        },
        EvaluationKind {
            reference_policy: "other-policy",
            ..evaluation_kind
        },
        EvaluationKind {
            scorer: ScorerIdentity {
                version: "unmatched implementation",
                ..evaluation_kind.scorer
            },
            ..evaluation_kind
        },
        EvaluationKind {
            scorer: ScorerIdentity {
                parameters: &other_parameters,
                ..evaluation_kind.scorer
            },
            ..evaluation_kind
        },
        EvaluationKind {
            mode: EvaluationMode::Grid,
            ..evaluation_kind
        },
        EvaluationKind {
            direction: ScoreDirection::HigherIsBetter,
            ..evaluation_kind
        },
        EvaluationKind {
            unit: ScoreUnit::Dimensionless,
            ..evaluation_kind
        },
        EvaluationKind {
            reference: Availability::Known("seed-reference"),
            ..evaluation_kind
        },
        EvaluationKind {
            scorer: ScorerIdentity {
                profile: "vinardo",
                ..evaluation_kind.scorer
            },
            ..evaluation_kind
        },
    ] {
        let incompatible_evaluation = Evaluation {
            kind: incompatible,
            ..evaluation
        };
        let incompatible_pose = Pose {
            evaluations: &[incompatible_evaluation],
            ..refined
        };
        assert!(validate(
            &[task],
            &[searched, incompatible_pose, second],
            &[scope],
            &ranks
        )
        .is_err());
    }
    let missing_geometry = Evaluation {
        geometry: EvaluatedGeometry::HistoricalUnavailable,
        ..evaluation
    };
    let historical = Pose {
        evaluations: &[missing_geometry],
        ..refined
    };
    validate(&[task], &[searched, historical], &[], &[]).unwrap();
    assert!(validate(&[task], &[searched, historical, second], &[scope], &ranks).is_err());

    let incorrect_signed_zero = Pose {
        projection: Some(ScoreProjection {
            value: Some(0.0),
            ..refined.projection.unwrap()
        }),
        ..refined
    };
    assert!(validate(&[task], &[searched, incorrect_signed_zero], &[], &[]).is_err());
    for status in [Availability::Unknown, Availability::NotEvaluated] {
        let unavailable_components = vina_components(ScoreComponent {
            value: status,
            ..unknown
        });
        let unavailable_evaluation = Evaluation {
            components: &unavailable_components,
            ..evaluation
        };
        let unavailable = Pose {
            evaluations: &[unavailable_evaluation],
            ..refined
        };
        assert!(validate(&[task], &[searched, unavailable], &[], &[]).is_err());
        let null_projection = Pose {
            projection: Some(ScoreProjection {
                value: None,
                ..refined.projection.unwrap()
            }),
            ..unavailable
        };
        validate(&[task], &[searched, null_projection], &[], &[]).unwrap();
        assert!(validate(
            &[task],
            &[searched, null_projection, second],
            &[scope],
            &ranks
        )
        .is_err());
    }

    let mut vina_not_applicable = vina_components(zero);
    vina_not_applicable
        .iter_mut()
        .find(|term| term.name == "reported_torsdof")
        .unwrap()
        .value = Availability::NotApplicable;
    let vina_unavailable_evaluation = Evaluation {
        components: &vina_not_applicable,
        ..evaluation
    };
    let vina_null_projection = Pose {
        evaluations: &[vina_unavailable_evaluation],
        projection: Some(ScoreProjection {
            component: "reported_torsdof",
            value: None,
            ..refined.projection.unwrap()
        }),
        ..refined
    };
    validate(&[task], &[searched, vina_null_projection], &[], &[]).unwrap();
    let vina_zero_projection = Pose {
        projection: Some(ScoreProjection {
            value: Some(0.0),
            ..vina_null_projection.projection.unwrap()
        }),
        ..vina_null_projection
    };
    assert!(validate(&[task], &[searched, vina_zero_projection], &[], &[]).is_err());

    let score = Task {
        operation: Operation::Score,
        ..task
    };
    let evaluated_input = Pose {
        key: PoseKey {
            stage: GeometryStage::EvaluatedInput,
            ..searched_key
        },
        evaluations: &[Evaluation {
            geometry: EvaluatedGeometry::Known(ligand_conf.id()),
            ..evaluation
        }],
        ..searched
    };
    validate(&[score], &[evaluated_input], &[], &[]).unwrap();
    assert!(validate(&[score], &[evaluated_input], &[scope], &[]).is_err());

    let rejected = Task {
        status: TaskStatus::PreparationRejected,
        receptor: None,
        ligand: None,
        attempts: &[],
        ..task
    };
    validate_chunk(&[], &[], &[rejected], &[], &[], &[]).unwrap();
    let failed = Task {
        status: TaskStatus::Failed,
        attempts: &attempts[..1],
        ..task
    };
    validate(&[failed], &[], &[], &[]).unwrap();
    validate(&[task], &[], &[], &[]).unwrap();
}

#[test]
fn term_registry_validates_native_profiles_modes_and_availability() {
    let receptor = PreparedIdentity::from_snapshot(&receptor(), BUDGET).unwrap();
    let ligand = PreparedIdentity::from_snapshot(&ligand(), BUDGET).unwrap();
    let receptor_conf = Conformer::new(&receptor.topology, FRAME, &[Vec3::ZERO]).unwrap();
    let ligand_conf = Conformer::new(&ligand.topology, FRAME, &ligand_coordinates()).unwrap();
    let topologies = [receptor.topology, ligand.topology];
    let conformers = [receptor_conf, ligand_conf];
    let [receptor_conf, ligand_conf] = &conformers;
    let mut key = pose_key(0, GeometryStage::EvaluatedInput);
    key.candidate.start = 0;
    let task = Task {
        key: key.attempt.task,
        operation: Operation::Score,
        status: TaskStatus::Completed,
        receptor: Some(receptor_conf.id()),
        ligand: Some(ligand_conf.id()),
        attempts: &[(key.attempt, AttemptStatus::Completed)],
    };
    let parameters = Digest::from_bytes(b"parameters");
    let validate = |profile, mode, components: &[ScoreComponent]| {
        let pose = Pose {
            key,
            parent: None,
            actual_receptor: receptor_conf.id(),
            geometry: ligand_conf.id(),
            evaluations: &[Evaluation {
                kind: EvaluationKind {
                    scorer: ScorerIdentity {
                        profile,
                        version: "v1",
                        parameters: &parameters,
                    },
                    mode,
                    precision: Precision::Fp64,
                    stage: "fixed-pose",
                    direction: ScoreDirection::LowerIsBetter,
                    unit: ScoreUnit::KcalPerMol,
                    reference_policy: "fixed-pose",
                    reference: Availability::NotApplicable,
                },
                geometry: EvaluatedGeometry::Known(ligand_conf.id()),
                components,
            }],
            projection: None,
        };
        validate_chunk(&topologies, &conformers, &[task], &[pose], &[], &[])
    };

    use EvaluationMode::{Direct, Grid, ImportedAutoGrid};
    for (profile, mode, forced) in [
        ("vina", Direct, &[][..]),
        ("vinardo", Grid, &[][..]),
        ("ad4", Direct, &[][..]),
        ("ad4", Grid, &["vdw", "hbond", "elec", "desolv"][..]),
        (
            "ad4",
            ImportedAutoGrid,
            &["vdw", "hbond", "elec", "desolv"][..],
        ),
        ("ferrum-s0", Direct, &[][..]),
        (
            "ferrum-s1",
            Direct,
            &[
                "pi_stacking",
                "cation_pi",
                "halogen_bond",
                "metal_coordination",
                "torsion_strain",
            ][..],
        ),
        (
            "ferrum-s2",
            Direct,
            &["metal_coordination", "torsion_strain"][..],
        ),
    ] {
        let mut row: Vec<_> = score_term_registry(profile, mode)
            .unwrap()
            .filter(|term| term.required)
            .map(|term| ScoreComponent {
                name: term.id,
                unit: term.unit,
                value: match term.availability {
                    TermAvailability::NotEvaluated => Availability::NotEvaluated,
                    TermAvailability::Unsupported => Availability::Unsupported,
                    _ => Availability::Known(0.0),
                },
                reason: None,
            })
            .collect();
        validate(profile, mode, &row).unwrap();

        for name in match profile {
            "vina" | "vinardo" => &[
                "box_penalty",
                "constraint_penalty",
                "conformational_divisor",
            ][..],
            "ad4" => &[
                "torsdof_used",
                "torsional_penalty",
                "intra_vdw",
                "intra_hbond",
                "intra_elec",
                "intra_desolv",
            ][..],
            _ => &[
                "inter_lj_repulsive",
                "inter_lj_attractive",
                "inter_steric_barrier",
                "intra_lj_repulsive",
                "intra_lj_attractive",
            ][..],
        } {
            assert!(
                row.iter().any(|term| &term.name == name),
                "missing {profile} {name}"
            );
        }
        if matches!(profile, "ferrum-s1" | "ferrum-s2") {
            for name in [
                "interaction_hydrophobic",
                "interaction_hydrogen_bond",
                "interaction_screened_formal_charge",
            ] {
                assert!(row.iter().any(
                    |term| term.name == name && matches!(term.value, Availability::Known(0.0))
                ));
            }
        }

        if profile == "ferrum-s2" {
            for name in ["pi_stacking", "cation_pi", "halogen_bond"] {
                let term = row.iter_mut().find(|term| term.name == name).unwrap();
                assert!(matches!(term.value, Availability::Known(0.0)));
                term.value = Availability::Unsupported;
                assert!(validate(profile, mode, &row).is_err());
                row.iter_mut().find(|term| term.name == name).unwrap().value =
                    Availability::Known(0.0);
            }
        }

        for name in forced {
            let term = row.iter_mut().find(|term| &term.name == name).unwrap();
            let original = *term;
            for value in [
                Availability::Known(0.0),
                Availability::Unknown,
                Availability::NotApplicable,
            ] {
                let term = row.iter_mut().find(|term| &term.name == name).unwrap();
                term.value = value;
                assert!(validate(profile, mode, &row).is_err());
            }
            *row.iter_mut().find(|term| &term.name == name).unwrap() = original;
        }

        if profile == "ad4" {
            let index = row
                .iter()
                .position(|term| term.name == "intra_vdw")
                .unwrap();
            let original = row[index];
            row[index].value = Availability::NotEvaluated;
            assert_eq!(
                validate(profile, mode, &row).is_err(),
                mode == ImportedAutoGrid
            );
            row[index] = original;
        }

        let index = row
            .iter()
            .position(|term| term.name == "reported_score")
            .unwrap();
        let reported = row[index];
        for (unit, value, reason) in [
            (ScoreUnit::Dimensionless, reported.value, None),
            (reported.unit, Availability::Known(f64::NAN), None),
            (reported.unit, Availability::Known(f64::INFINITY), None),
            (reported.unit, reported.value, Some("unexpected reason")),
            (reported.unit, Availability::Unknown, Some(" 	")),
            (reported.unit, Availability::NotApplicable, None),
            (reported.unit, Availability::Unsupported, None),
        ] {
            row[index] = ScoreComponent {
                unit,
                value,
                reason,
                ..reported
            };
            assert!(validate(profile, mode, &row).is_err());
        }
        row[index] = reported;
        row.push(reported);
        assert!(validate(profile, mode, &row).is_err());
        row.last_mut().unwrap().name = "unregistered";
        assert!(validate(profile, mode, &row).is_err());
        row.pop();
        row.remove(index);
        assert!(validate(profile, mode, &row).is_err());
    }

    let mut s1_components: Vec<_> = score_term_registry("ferrum-s1", Direct)
        .unwrap()
        .filter(|term| term.required)
        .map(|term| ScoreComponent {
            name: term.id,
            unit: term.unit,
            value: if term.availability == TermAvailability::Unsupported {
                Availability::Unsupported
            } else {
                Availability::Known(0.0)
            },
            reason: None,
        })
        .collect();
    let partial_term = s1_components
        .iter_mut()
        .find(|term| term.name == "pi_stacking")
        .unwrap();
    partial_term.value = Availability::Unsupported;
    let projection = ScoreProjection {
        evaluation: 0,
        component: "pi_stacking",
        value: None,
    };
    let s1_pose = Pose {
        key,
        parent: None,
        actual_receptor: receptor_conf.id(),
        geometry: ligand_conf.id(),
        evaluations: &[Evaluation {
            kind: EvaluationKind {
                scorer: ScorerIdentity {
                    profile: "ferrum-s1",
                    version: "v1",
                    parameters: &parameters,
                },
                mode: Direct,
                precision: Precision::Fp64,
                stage: "fixed-pose",
                direction: ScoreDirection::LowerIsBetter,
                unit: ScoreUnit::KcalPerMol,
                reference_policy: "fixed-pose",
                reference: Availability::NotApplicable,
            },
            geometry: EvaluatedGeometry::Known(ligand_conf.id()),
            components: &s1_components,
        }],
        projection: Some(projection),
    };
    validate_chunk(&topologies, &conformers, &[task], &[s1_pose], &[], &[]).unwrap();
    let s1_zero_projection = Pose {
        projection: Some(ScoreProjection {
            value: Some(0.0),
            ..projection
        }),
        ..s1_pose
    };
    assert!(validate_chunk(
        &topologies,
        &conformers,
        &[task],
        &[s1_zero_projection],
        &[],
        &[]
    )
    .is_err());

    for (profile, mode) in [
        ("unregistered", Direct),
        ("ferrum-s0", Grid),
        ("ferrum-s1", Grid),
        ("vina", ImportedAutoGrid),
        ("vinardo", ImportedAutoGrid),
    ] {
        assert!(score_term_registry(profile, mode).is_err());
        assert!(validate(profile, mode, &[]).is_err());
    }
}

#[test]
fn request_requires_valid_scientific_settings_and_snapshot_budget() {
    let ligand = ligand();
    let too_small = SnapshotBudget {
        source_bytes: 1,
        ..BUDGET
    };
    assert!(PreparedIdentity::from_snapshot(&ligand, too_small).is_err());
    let too_few_exclusions = SnapshotBudget {
        bonded_exclusions: 0,
        ..BUDGET
    };
    assert!(PreparedIdentity::from_snapshot(&ligand, too_few_exclusions).is_err());
    let ligand = PreparedIdentity::from_snapshot(&ligand, BUDGET).unwrap();
    let receptor = PreparedIdentity::from_snapshot(&receptor(), BUDGET).unwrap();
    let ligand = Conformer::new(&ligand.topology, FRAME, &ligand_coordinates()).unwrap();
    let receptor = Conformer::new(&receptor.topology, FRAME, &[Vec3::ZERO]).unwrap();
    let parameters = Digest::from_bytes(b"parameters");
    let policies = [
        (PolicyKind::Objective, Digest::from_bytes(b"objective")),
        (PolicyKind::Reporting, Digest::from_bytes(b"reporting")),
    ];
    let request = standard_request(&receptor, &ligand, &parameters, &policies);
    assert!(request.digest().is_err());
    let mut score = ScientificRequest {
        operation: Operation::Score,
        objective: ScientificObjective::Direct,
        effort: RequestedEffort::Score,
        search_box: None,
        ..request
    };
    score.digest().unwrap();
    score.objective = ScientificObjective::Grid {
        spacing_angstrom: f64::NAN,
    };
    assert!(score.digest().is_err());
    let duplicate = [
        policies[0].clone(),
        policies[1].clone(),
        policies[1].clone(),
    ];
    score.objective = ScientificObjective::Direct;
    score.policies = &duplicate;
    assert!(score.digest().is_err());
}
