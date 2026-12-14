//! WS28-A: result schema registry, canonical identities, scores and ranks.
use fd_core::result_schema::*;
use fd_core::ScoreDirection;
use std::collections::BTreeMap;

// ------------------------------------------------------------------ hashing

#[test]
fn sha256_matches_the_published_vectors() {
    let hex = |d: [u8; 32]| {
        d.iter().fold(String::new(), |mut s, b| {
            use std::fmt::Write;
            write!(s, "{b:02x}").unwrap();
            s
        })
    };
    assert_eq!(
        hex(sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(sha256(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // Padding boundaries: 55, 56 and 64 bytes.
    // Expected: `head -c N /dev/zero | tr '\0' a | sha256sum`.
    for (n, expected) in [
        (
            55usize,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            63,
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            65,
            "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0",
        ),
    ] {
        let data = vec![b'a'; n];
        assert_eq!(sha256(&data), sha256(&data.clone()));
        assert_eq!(hex(sha256(&data)), expected, "{n} bytes");
    }
    assert_eq!(
        hex(sha256(&vec![b'a'; 1_000_000])),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
    assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
    assert_eq!(fnv1a64(b"a"), 0xaf63dc4c8601ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x85944171f73967e8);
}

// ------------------------------------------------------------------- schema

#[test]
fn registry_is_frozen_unique_and_typed() {
    let counts = [
        (TableKind::Molecules, 15),
        (TableKind::Conformers, 11),
        (TableKind::Tasks, 17),
        (TableKind::Poses, 28),
    ];
    for (kind, n) in counts {
        let t = table(kind);
        assert_eq!(t.kind, kind);
        assert_eq!(t.fields.len(), n, "{kind:?}");
        let mut names: Vec<_> = t.fields.iter().map(|f| f.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n, "duplicate column in {kind:?}");
        assert_eq!(t.key[0], "chunk_id");
        for k in t.key {
            let f = t.fields.iter().find(|f| f.name == *k).expect("key column");
            assert!(!f.nullable, "key {k} must be required");
        }
    }
    // Coordinates: a required list of required angstrom floats; no JSON blobs.
    for (kind, name) in [
        (TableKind::Conformers, "coordinates_xyz"),
        (TableKind::Poses, "coordinates_xyz"),
    ] {
        let f = table(kind).fields.iter().find(|f| f.name == name).unwrap();
        assert!(!f.nullable);
        let DataType::List(item) = f.data_type else {
            panic!("not a list")
        };
        assert_eq!(
            (item.data_type, item.nullable, item.unit),
            (DataType::Float64, false, "angstrom")
        );
    }
    // Unknown graph (null) is distinguishable from an empty authoritative one.
    let bonds = table(TableKind::Molecules)
        .fields
        .iter()
        .find(|f| f.name == "bonds")
        .unwrap();
    assert!(bonds.nullable);
    let rank = table(TableKind::Poses)
        .fields
        .iter()
        .find(|f| f.name == "rank")
        .unwrap();
    assert!(rank.nullable && rank.data_type == DataType::UInt64);
    let formal = match table(TableKind::Molecules)
        .fields
        .iter()
        .find(|f| f.name == "atoms")
        .unwrap()
        .data_type
    {
        DataType::List(item) => match item.data_type {
            DataType::Struct(fields) => fields.iter().find(|f| f.name == "formal_charge").unwrap(),
            _ => panic!(),
        },
        _ => panic!(),
    };
    assert!(
        formal.nullable,
        "an unknown formal charge is null, a neutral atom is 0"
    );
    // Distinct fingerprints, stable across calls.
    let fingerprints: Vec<String> = TableKind::ALL
        .iter()
        .map(|k| schema_fingerprint(*k))
        .collect();
    for (i, a) in fingerprints.iter().enumerate() {
        assert!(a.starts_with("sha256:") && a.len() == 7 + 64);
        assert_eq!(a, &schema_fingerprint(TableKind::ALL[i]));
        for b in &fingerprints[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(registry_fingerprint(), registry_fingerprint());
}

#[test]
fn enum_labels_are_exact_strings_that_round_trip() {
    for k in TableKind::ALL {
        assert_eq!(TableKind::parse(k.as_str()).unwrap(), *k);
    }
    for o in Operation::ALL {
        assert_eq!(Operation::parse(o.as_str()).unwrap(), *o);
    }
    for s in ScoreStage::ALL {
        assert_eq!(ScoreStage::parse(s.as_str()).unwrap(), *s);
    }
    for a in Availability::ALL {
        assert_eq!(Availability::parse(a.as_str()).unwrap(), *a);
    }
    assert_eq!(Operation::ScoreOnly.as_str(), "score_only");
    assert!(Operation::parse("Dock").is_err(), "labels are case-exact");
    assert!(
        Operation::parse("0").is_err(),
        "a discriminant is not a label"
    );
    assert_eq!(
        score_direction_label(ScoreDirection::LowerIsBetter),
        "lower_is_better"
    );
    assert!(parse_score_direction("up").is_err());
}

#[test]
fn file_metadata_negotiation_rejects_unknown_majors_and_drift() {
    let meta = FileMetadata::current(TableKind::Poses, "run-1", "000000").unwrap();
    let pairs: Vec<(String, String)> = meta
        .to_pairs()
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    assert_eq!(FileMetadata::from_pairs(&pairs).unwrap(), meta);
    let with = |key: &str, value: &str| -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    if k == key {
                        value.to_owned()
                    } else {
                        v.clone()
                    },
                )
            })
            .collect()
    };
    assert!(FileMetadata::from_pairs(&with("fd.schema_major", "2")).is_err());
    assert!(FileMetadata::from_pairs(&with("fd.schema_fingerprint", "sha256:00")).is_err());
    assert!(FileMetadata::from_pairs(&with("fd.unit_convention", "nm")).is_err());
    assert!(FileMetadata::from_pairs(&with("fd.table_kind", "ligands")).is_err());
    // A newer minor is additive: accepted, fingerprint may differ.
    let newer = FileMetadata::from_pairs(&with("fd.schema_minor", "7")).unwrap();
    assert_eq!(newer.schema_minor, 7);
    let mut dup = pairs.clone();
    dup.push(("fd.run_id".into(), "other".into()));
    assert!(FileMetadata::from_pairs(&dup).is_err());
    assert!(FileMetadata::from_pairs(&pairs[..3]).is_err());
    assert!(FileMetadata::current(TableKind::Tasks, "", "0").is_err());
}

// --------------------------------------------------------------- identities

fn atom(
    element: &str,
    name: &str,
    formal: Option<i32>,
    q: f64,
    raw: &str,
    h: &str,
) -> AtomIdentity {
    AtomIdentity {
        element: element.into(),
        atom_name: Some(name.into()),
        serial: None,
        formal_charge: formal,
        partial_charge: Some(q),
        raw_type: raw.into(),
        isotope: None,
        h_state: h.into(),
    }
}

fn bond(a: u64, b: u64, order: &str) -> BondIdentity {
    BondIdentity {
        atom_a: a,
        atom_b: b,
        order: order.into(),
        stereo: None,
    }
}

fn molecule() -> MoleculeIdentity {
    MoleculeIdentity {
        role: "ligand".into(),
        prepared_schema: "fdmol-v1".into(),
        chemical_state_id: "protonation:pH7.4;tautomer:1".into(),
        net_charge: Some(0),
        hydrogen_policy: "united-nonpolar-polar-retained".into(),
        bond_source: "authoritative-graph".into(),
        atoms: vec![
            atom("C", "C1", Some(0), 0.04, "C", "none"),
            atom("O", "O1", Some(0), -0.39, "OA", "none"),
            atom("H", "HO1", None, 0.13, "HD", "polar"),
        ],
        bonds: Some(vec![bond(0, 1, "single"), bond(1, 2, "single")]),
        torsions: Some(vec![TorsionIdentity {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![2],
        }]),
    }
}

#[test]
fn molecule_identity_separates_what_changes_the_chemistry() {
    let base = molecule();
    let id = molecule_id(&base).unwrap();
    assert!(id.starts_with("sha256:"));
    assert_eq!(id, molecule_id(&base.clone()).unwrap());
    let differs = |mutate: &dyn Fn(&mut MoleculeIdentity)| {
        let mut m = base.clone();
        mutate(&mut m);
        assert_ne!(molecule_id(&m).unwrap(), id);
    };
    differs(&|m| m.atoms.swap(0, 1)); // atom order
    differs(&|m| m.chemical_state_id = "protonation:pH5.0;tautomer:1".into()); // protonation
    differs(&|m| m.atoms[1].formal_charge = Some(-1)); // charge
    differs(&|m| m.atoms[0].formal_charge = None); // unknown is not neutral
    differs(&|m| m.atoms[1].partial_charge = Some(-0.38));
    differs(&|m| m.net_charge = None);
    differs(&|m| m.bonds.as_mut().unwrap()[0].order = "double".into());
    differs(&|m| m.bonds = None); // unknown graph
    differs(&|m| m.bonds = Some(vec![])); // authoritative empty graph
    differs(&|m| m.torsions = None);
    differs(&|m| m.atoms[2].h_state = "generated".into());
    // Unknown graph and empty authoritative graph are different from each other.
    let (mut unknown, mut empty) = (base.clone(), base.clone());
    unknown.bonds = None;
    empty.bonds = Some(vec![]);
    assert_ne!(molecule_id(&unknown).unwrap(), molecule_id(&empty).unwrap());
    // Bond listing order and direction do not matter; atom order does.
    let mut reordered = base.clone();
    reordered.bonds = Some(vec![bond(2, 1, "single"), bond(1, 0, "single")]);
    assert_eq!(molecule_id(&reordered).unwrap(), id);
    // Unicode names are compared bytewise: NFC and NFD spellings differ.
    let (mut nfc, mut nfd) = (base.clone(), base.clone());
    nfc.atoms[0].atom_name = Some("C\u{e1}".into());
    nfd.atoms[0].atom_name = Some("Ca\u{301}".into());
    assert_ne!(molecule_id(&nfc).unwrap(), molecule_id(&nfd).unwrap());
    // Invalid inputs are rejected, never hashed.
    let mut bad = base.clone();
    bad.bonds = Some(vec![bond(0, 9, "single")]);
    assert!(molecule_id(&bad).is_err());
    bad.bonds = Some(vec![bond(0, 1, "single"), bond(1, 0, "single")]);
    assert!(molecule_id(&bad).is_err(), "duplicate undirected bond");
    bad.bonds = Some(vec![bond(1, 1, "single")]);
    assert!(molecule_id(&bad).is_err());
    let mut nan = base.clone();
    nan.atoms[0].partial_charge = Some(f64::NAN);
    assert!(matches!(molecule_id(&nan), Err(SchemaError::NonFinite(_))));
    let mut empty_atoms = base.clone();
    empty_atoms.atoms.clear();
    assert!(molecule_id(&empty_atoms).is_err());
    let mut torsion = base;
    torsion.torsions = Some(vec![TorsionIdentity {
        parent_atom: 0,
        child_atom: 7,
        moving_atoms: vec![],
    }]);
    assert!(molecule_id(&torsion).is_err());
}

#[test]
fn conformer_identity_treats_signed_zero_as_one_geometry_but_stores_bits() {
    let mid = molecule_id(&molecule()).unwrap();
    let xyz = [0.0, 1.5, -2.25, 3.0, 0.5, 0.125, -1.0, 2.0, 0.75];
    let id = conformer_id(&mid, "receptor", 3, &xyz).unwrap();
    let mut negative_zero = xyz;
    negative_zero[0] = -0.0;
    assert_eq!(
        conformer_id(&mid, "receptor", 3, &negative_zero).unwrap(),
        id
    );
    // A one-ulp change, another frame, another molecule or atom count differ.
    let mut nudged = xyz;
    nudged[1] = f64::from_bits(xyz[1].to_bits() + 1);
    assert_ne!(conformer_id(&mid, "receptor", 3, &nudged).unwrap(), id);
    assert_ne!(conformer_id(&mid, "ligand-local", 3, &xyz).unwrap(), id);
    assert_ne!(
        conformer_id("sha256:other", "receptor", 3, &xyz).unwrap(),
        id
    );
    // Invalid: wrong length, non-finite, zero atoms, overflow.
    assert!(conformer_id(&mid, "receptor", 2, &xyz).is_err());
    let mut inf = xyz;
    inf[4] = f64::INFINITY;
    assert!(matches!(
        conformer_id(&mid, "receptor", 3, &inf),
        Err(SchemaError::NonFinite(_))
    ));
    assert!(conformer_id(&mid, "receptor", 0, &[]).is_err());
    assert!(coordinate_len(u64::MAX).is_err());
    assert_eq!(coordinate_len(4).unwrap(), 12);
}

fn request() -> RequestIdentity {
    let mut policy = BTreeMap::new();
    policy.insert("num_chains".to_owned(), "64".to_owned());
    policy.insert("max_evaluations".to_owned(), "100000".to_owned());
    RequestIdentity {
        operation: Operation::Dock,
        scorer: ScorerIdentity {
            profile_id: "vina".into(),
            profile_version: "1".into(),
            parameter_digest: "sha256:aa".into(),
            evaluation_mode: EvaluationMode::Grid,
            requested_precision: Precision::Fp64,
        },
        seed: Some(7),
        input_ligand_id: "sha256:lig".into(),
        input_receptor_ids: vec!["sha256:r2".into(), "sha256:r1".into()],
        policy,
    }
}

fn execution() -> ObservedExecution {
    ObservedExecution {
        backend: "cpu".into(),
        device_name: None,
        driver_version: None,
        kernel_digest: None,
        binary_version: "0.1.0".into(),
        observed_precision: Precision::Fp64,
        rng_policy: "philox-v1".into(),
    }
}

#[test]
fn request_digest_covers_the_science_and_nothing_about_storage() {
    let base = request();
    let digest = request_digest(&base).unwrap();
    // Policy insertion order and receptor member order are not identity.
    let mut reversed = base.clone();
    reversed.policy = base
        .policy
        .iter()
        .rev()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    reversed.input_receptor_ids.reverse();
    assert_eq!(request_digest(&reversed).unwrap(), digest);
    let differs = |mutate: &dyn Fn(&mut RequestIdentity)| {
        let mut r = base.clone();
        mutate(&mut r);
        assert_ne!(request_digest(&r).unwrap(), digest);
    };
    differs(&|r| r.seed = Some(8));
    differs(&|r| r.seed = None);
    differs(&|r| {
        r.policy.insert("max_evaluations".into(), "100001".into());
    });
    differs(&|r| {
        r.policy.insert("rank_policy".into(), "x".into());
    });
    differs(&|r| r.scorer.profile_id = "vinardo".into());
    differs(&|r| r.scorer.parameter_digest = "sha256:bb".into());
    differs(&|r| r.scorer.evaluation_mode = EvaluationMode::Direct);
    differs(&|r| r.scorer.requested_precision = Precision::Fp32);
    differs(&|r| r.operation = Operation::Minimize);
    differs(&|r| r.input_ligand_id = "sha256:lig2".into());
    differs(&|r| r.input_receptor_ids.push("sha256:r3".into()));
    let mut duplicate = base.clone();
    duplicate.input_receptor_ids = vec!["a".into(), "a".into()];
    assert!(request_digest(&duplicate).is_err());
    // Observed execution is a separate identity: it never changes the request
    // digest, and the two domains never coincide.
    let observed = execution_identity(&execution()).unwrap();
    assert_ne!(observed, digest);
    let mut gpu = execution();
    gpu.backend = "cuda".into();
    gpu.device_name = Some("NVIDIA RTX".into());
    gpu.driver_version = Some("580".into());
    gpu.kernel_digest = Some("sha256:ptx".into());
    gpu.observed_precision = Precision::Fp32;
    assert_ne!(execution_identity(&gpu).unwrap(), observed);
    assert_eq!(request_digest(&base).unwrap(), digest);
    let mut unknown = execution();
    unknown.device_name = Some(String::new());
    assert_ne!(
        execution_identity(&unknown).unwrap(),
        observed,
        "unknown is not empty"
    );
    let mut no_backend = execution();
    no_backend.backend.clear();
    assert!(execution_identity(&no_backend).is_err());
}

#[test]
fn pose_and_attempt_ids_follow_lineage_not_rank() {
    let a0 = attempt_id("task-1", 0);
    assert_eq!(a0, "task-1#attempt-0");
    assert_ne!(a0, attempt_id("task-1", 1));
    let id = pose_id("run", "task-1", &a0, 3, CoordinateStage::Search).unwrap();
    assert_eq!(
        id,
        pose_id("run", "task-1", &a0, 3, CoordinateStage::Search).unwrap()
    );
    for other in [
        pose_id("run2", "task-1", &a0, 3, CoordinateStage::Search),
        pose_id("run", "task-2", &a0, 3, CoordinateStage::Search),
        pose_id(
            "run",
            "task-1",
            &attempt_id("task-1", 1),
            3,
            CoordinateStage::Search,
        ),
        pose_id("run", "task-1", &a0, 4, CoordinateStage::Search),
        pose_id("run", "task-1", &a0, 3, CoordinateStage::Refined),
    ] {
        assert_ne!(other.unwrap(), id);
    }
    assert!(pose_id("", "t", "a", 0, CoordinateStage::Final).is_err());
}

// ------------------------------------------------------------ scores & ranks

fn evaluation(rank_score: Option<f64>) -> EvaluationRecord {
    EvaluationRecord {
        stage: ScoreStage::Final,
        geometry_association: GeometryAssociation::SameStored,
        geometry_id: Some("sha256:geom".into()),
        profile_id: "vina".into(),
        profile_version: "1".into(),
        parameter_digest: "sha256:aa".into(),
        evaluation_mode: EvaluationMode::Direct,
        precision: Precision::Fp64,
        direction: ScoreDirection::LowerIsBetter,
        unit: "kcal/mol".into(),
        reference_convention: "vina-intra-reference".into(),
        reference_id: Some("sha256:ref".into()),
        rank_score,
        reported_score: rank_score,
        search_objective: rank_score,
        components: vec![
            ScoreComponent::measured("inter", "kcal/mol", -7.5).unwrap(),
            ScoreComponent::measured("box_penalty", "kcal/mol", 0.0).unwrap(),
            ScoreComponent::unavailable(
                "receptor_strain",
                "kcal/mol",
                Availability::Unsupported,
                Some("no receptor flexibility"),
            )
            .unwrap(),
        ],
    }
}

#[test]
fn components_keep_measured_zero_apart_from_missing_values() {
    let zero = ScoreComponent::measured("box_penalty", "kcal/mol", 0.0).unwrap();
    assert_eq!(
        (zero.availability, zero.value),
        (Availability::Measured, Some(0.0))
    );
    for a in [
        Availability::Unsupported,
        Availability::NotEvaluated,
        Availability::Unknown,
        Availability::NotApplicable,
    ] {
        let c = ScoreComponent::unavailable("solvation", "kcal/mol", a, None).unwrap();
        assert_eq!(c.value, None, "{a:?} is not zero");
    }
    assert!(ScoreComponent::unavailable("x", "u", Availability::Measured, None).is_err());
    assert!(ScoreComponent::measured("x", "u", f64::NAN).is_err());
    assert!(ScoreComponent::measured("", "u", 1.0).is_err());
    let mut carrying = ScoreComponent::unavailable("x", "u", Availability::Unknown, None).unwrap();
    carrying.value = Some(0.0);
    assert!(
        carrying.validate().is_err(),
        "an unavailable term must not hold a zero"
    );
    assert!(ScoreComponent::unavailable("x", "u", Availability::Unknown, Some("")).is_err());
}

#[test]
fn evaluations_validate_geometry_terms_and_comparability() {
    evaluation(Some(-7.5)).checked().unwrap();
    let mut unregistered = evaluation(Some(-7.5));
    unregistered.profile_id = "vinardo".into();
    unregistered.validate().unwrap();
    unregistered.profile_id = "unregistered".into();
    assert_eq!(
        unregistered.validate(),
        Err(SchemaError::Invalid(
            "unregistered scorer profile_id \"unregistered\"".into()
        ))
    );
    let mut dup = evaluation(Some(-7.5));
    dup.components
        .push(ScoreComponent::measured("inter", "kcal/mol", 1.0).unwrap());
    assert!(dup.validate().is_err(), "duplicate term");
    let mut nonfinite = evaluation(Some(-7.5));
    nonfinite.reported_score = Some(f64::INFINITY);
    assert!(nonfinite.validate().is_err());
    let mut historical = evaluation(Some(-7.5));
    historical.geometry_association = GeometryAssociation::HistoricalUnavailable;
    assert!(
        historical.validate().is_err(),
        "a retained id with an unavailable geometry"
    );
    historical.geometry_id = None;
    historical.validate().unwrap();
    let mut headless = evaluation(Some(-7.5));
    headless.geometry_id = None;
    assert!(headless.validate().is_err());
    // Comparability: same kcal/mol is not enough.
    let a = evaluation(Some(-7.5));
    ensure_comparable(&a, &evaluation(Some(-6.0))).unwrap();
    for mutate in [
        (|e: &mut EvaluationRecord| e.profile_id = "ad4".into()) as fn(&mut EvaluationRecord),
        |e| e.parameter_digest = "sha256:zz".into(),
        |e| e.evaluation_mode = EvaluationMode::Grid,
        |e| e.direction = ScoreDirection::HigherIsBetter,
        |e| e.reference_convention = "none".into(),
        |e| e.reference_id = None,
    ] {
        let mut b = evaluation(Some(-6.0));
        mutate(&mut b);
        assert!(ensure_comparable(&a, &b).is_err());
    }
    let g = comparison_group_id(&a, "state-1", "receptor").unwrap();
    assert_eq!(
        g,
        comparison_group_id(&evaluation(Some(-1.0)), "state-1", "receptor").unwrap()
    );
    assert_ne!(g, comparison_group_id(&a, "state-2", "receptor").unwrap());
    assert_ne!(g, comparison_group_id(&a, "state-1", "other").unwrap());
}

fn scope(
    kind: RankScopeKind,
    primary: bool,
    tie: TiePolicy,
    direction: ScoreDirection,
) -> RankScope {
    RankScope {
        scope_id: "scope-final".into(),
        kind,
        comparison_group_id: "group".into(),
        final_stage: ScoreStage::Final,
        direction,
        tie_policy: tie,
        primary,
    }
}

fn member(id: &str, rank: Option<u64>, score: Option<f64>) -> ScopedRank {
    ScopedRank {
        pose_id: id.into(),
        rank,
        score,
    }
}

#[test]
fn rank_scopes_distinguish_null_from_zero_and_enforce_contiguity() {
    let primary = scope(
        RankScopeKind::TaskFinal,
        true,
        TiePolicy::StableOrdinal,
        ScoreDirection::LowerIsBetter,
    );
    validate_rank_scope(
        &primary,
        &[
            member("a", Some(1), Some(-9.0)),
            member("b", Some(2), Some(-8.0)),
            member("c", Some(3), Some(-7.0)),
        ],
    )
    .unwrap();
    validate_rank_scope(&primary, &[]).unwrap();
    // Equal scores may still have distinct ranks (stable order).
    validate_rank_scope(
        &primary,
        &[
            member("a", Some(1), Some(-9.0)),
            member("b", Some(2), Some(-9.0)),
        ],
    )
    .unwrap();
    let bad = |members: &[ScopedRank]| {
        assert!(
            validate_rank_scope(&primary, members).is_err(),
            "{members:?}"
        )
    };
    bad(&[member("a", Some(0), Some(-9.0))]); // zero is not a rank
    bad(&[member("a", None, Some(-9.0))]); // unranked member of a primary scope
    bad(&[
        member("a", Some(1), Some(-9.0)),
        member("b", Some(3), Some(-8.0)),
    ]); // gap
    bad(&[
        member("a", Some(1), Some(-9.0)),
        member("b", Some(1), Some(-8.0)),
    ]); // duplicate
    bad(&[
        member("a", Some(2), Some(-9.0)),
        member("b", Some(1), Some(-8.0)),
    ]); // inversion
    bad(&[member("a", Some(1), None)]); // a ranked pose has a score
    bad(&[member("a", Some(1), Some(f64::NAN))]);
    bad(&[
        member("a", Some(1), Some(-1.0)),
        member("a", Some(2), Some(0.0)),
    ]);
    // Direction flips the order check.
    let higher = scope(
        RankScopeKind::TaskFinal,
        true,
        TiePolicy::StableOrdinal,
        ScoreDirection::HigherIsBetter,
    );
    validate_rank_scope(
        &higher,
        &[
            member("a", Some(1), Some(9.0)),
            member("b", Some(2), Some(8.0)),
        ],
    )
    .unwrap();
    assert!(validate_rank_scope(
        &higher,
        &[
            member("a", Some(1), Some(8.0)),
            member("b", Some(2), Some(9.0))
        ]
    )
    .is_err());
    // A non-primary scope may leave members unranked (null), never zero.
    let seed = scope(
        RankScopeKind::PerSeedHistorical,
        false,
        TiePolicy::StableOrdinal,
        ScoreDirection::LowerIsBetter,
    );
    validate_rank_scope(
        &seed,
        &[member("a", Some(1), Some(-9.0)), member("b", None, None)],
    )
    .unwrap();
    // Competition ranks share the best rank of a tie group.
    let competition = scope(
        RankScopeKind::PerSeedHistorical,
        false,
        TiePolicy::Competition,
        ScoreDirection::LowerIsBetter,
    );
    validate_rank_scope(
        &competition,
        &[
            member("a", Some(1), Some(-9.0)),
            member("b", Some(1), Some(-9.0)),
            member("c", Some(3), Some(-5.0)),
        ],
    )
    .unwrap();
    assert!(validate_rank_scope(
        &competition,
        &[
            member("a", Some(1), Some(-9.0)),
            member("b", Some(2), Some(-9.0))
        ]
    )
    .is_err());
    // A per-seed scope is never the primary ranking; a primary needs unique ranks.
    assert!(scope(
        RankScopeKind::PerSeedHistorical,
        true,
        TiePolicy::StableOrdinal,
        ScoreDirection::LowerIsBetter
    )
    .validate()
    .is_err());
    assert!(scope(
        RankScopeKind::PooledEnsemble,
        true,
        TiePolicy::Competition,
        ScoreDirection::LowerIsBetter
    )
    .validate()
    .is_err());
    scope(
        RankScopeKind::PooledEnsemble,
        true,
        TiePolicy::StableOrdinal,
        ScoreDirection::LowerIsBetter,
    )
    .checked()
    .unwrap();
}

// ------------------------------------------------------------ pose and task

fn pose(task: &str, attempt: &str, n: u64, rank: Option<u64>, score: f64) -> PoseRecord {
    let id = pose_id("run", task, attempt, n, CoordinateStage::Final).unwrap();
    let mut eval = evaluation(Some(score));
    eval.geometry_id = Some(id.clone());
    PoseRecord {
        pose_id: id,
        task_id: task.into(),
        attempt_id: attempt.into(),
        candidate_id: n,
        parent: None,
        role: PoseRole::Final,
        stage: CoordinateStage::Final,
        ligand_conformer_id: "lc".into(),
        receptor_conformer_id: "rc".into(),
        frame_id: "receptor".into(),
        atom_count: 2,
        coordinates_xyz: vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        rank,
        rank_scope_id: rank.map(|_| "scope-final".to_owned()),
        source_rank: rank,
        evaluations: vec![eval],
        designated_evaluation: Some(0),
        valid: true,
        validity_status: "ok".into(),
    }
}

fn dock_task(retained: u64) -> TaskRecord {
    TaskRecord {
        task_id: "t1".into(),
        run_id: "run".into(),
        logical_ordinal: 0,
        operation: Operation::Dock,
        request_digest: "sha256:req".into(),
        execution_identity_id: Some("sha256:exec".into()),
        status: TaskStatus::Completed,
        error_code: None,
        requested_modes: 9,
        retained_count: retained,
        work_evaluations: Some(150),
        attempts: vec![
            AttemptRecord {
                attempt_id: attempt_id("t1", 0),
                retry_ordinal: 0,
                status: AttemptStatus::Failed,
                spent_evaluations: Some(50),
                execution_identity_id: None,
            },
            AttemptRecord {
                attempt_id: attempt_id("t1", 1),
                retry_ordinal: 1,
                status: AttemptStatus::Succeeded,
                spent_evaluations: Some(100),
                execution_identity_id: Some("sha256:exec".into()),
            },
        ],
        rank_scopes: vec![scope(
            RankScopeKind::TaskFinal,
            true,
            TiePolicy::StableOrdinal,
            ScoreDirection::LowerIsBetter,
        )],
    }
}

fn good_poses() -> Vec<PoseRecord> {
    let a = attempt_id("t1", 1);
    vec![
        pose("t1", &a, 0, Some(1), -9.0),
        pose("t1", &a, 1, Some(2), -8.0),
    ]
}

#[test]
fn a_valid_task_may_retain_fewer_modes_than_requested() {
    let task = dock_task(2);
    validate_task_poses(&task, &good_poses()).unwrap();
    // Flat columns are exactly the designated evaluation.
    let p = &good_poses()[0];
    let flat = p.flat_projection().unwrap();
    p.check_flat_projection(Some(&flat)).unwrap();
    let mut drifted = flat.clone();
    drifted.reported_score = Some(-9.0000001);
    assert!(p.check_flat_projection(Some(&drifted)).is_err());
    assert!(p.check_flat_projection(None).is_err());
    let mut negative_zero = flat;
    negative_zero.search_objective = Some(0.0);
    let mut q = p.clone();
    q.evaluations[0].search_objective = Some(-0.0);
    assert!(
        q.check_flat_projection(Some(&negative_zero)).is_err(),
        "bitwise projection"
    );
}

#[test]
fn tasks_and_poses_reject_failed_attempts_duplicates_and_ownership_errors() {
    let task = dock_task(2);
    let mut poses = good_poses();
    // A successful pose on the failed attempt.
    poses[1].attempt_id = attempt_id("t1", 0);
    assert!(validate_task_poses(&task, &poses).is_err());
    // Unknown attempt, other task, duplicate id, count mismatch.
    let mut other = good_poses();
    other[1].attempt_id = "t1#attempt-9".into();
    assert!(validate_task_poses(&task, &other).is_err());
    let mut foreign = good_poses();
    foreign[1].task_id = "t2".into();
    assert!(validate_task_poses(&task, &foreign).is_err());
    let mut duplicate = good_poses();
    duplicate[1].pose_id = duplicate[0].pose_id.clone();
    assert!(validate_task_poses(&task, &duplicate).is_err());
    assert!(validate_task_poses(&dock_task(3), &good_poses()).is_err());
    // A pose naming a scope its task does not define.
    let mut stray = good_poses();
    stray[0].rank_scope_id = Some("elsewhere".into());
    assert!(validate_task_poses(&task, &stray).is_err());
    // Task-level rules.
    let mut over = dock_task(2);
    over.requested_modes = 1;
    assert!(over.validate().is_err(), "more retained than requested");
    let mut ends_failed = dock_task(2);
    ends_failed.attempts[1].status = AttemptStatus::Failed;
    assert!(
        ends_failed.validate().is_err(),
        "completed on a failed attempt"
    );
    let mut wrong_ordinal = dock_task(2);
    wrong_ordinal.attempts[1].retry_ordinal = 5;
    assert!(wrong_ordinal.validate().is_err());
    let mut foreign_attempt = dock_task(2);
    foreign_attempt.attempts[0].attempt_id = "other#attempt-0".into();
    assert!(foreign_attempt.validate().is_err());
    let mut two_primary = dock_task(2);
    let mut second = two_primary.rank_scopes[0].clone();
    second.scope_id = "scope-2".into();
    two_primary.rank_scopes.push(second);
    assert!(two_primary.validate().is_err());
    let mut no_primary = dock_task(2);
    no_primary.rank_scopes.clear();
    assert!(
        no_primary.validate().is_err(),
        "retained poses need a primary scope"
    );
    let mut empty_completed = dock_task(0);
    empty_completed.rank_scopes.clear();
    assert!(
        empty_completed.validate().is_err(),
        "completed with no pose"
    );
}

#[test]
fn effort_is_unknown_unless_every_attempt_is_known() {
    let mut task = dock_task(2);
    task.attempts[0].spent_evaluations = None;
    assert!(
        task.validate().is_err(),
        "a total over an unknown attempt must be unknown"
    );
    task.work_evaluations = None;
    task.validate().unwrap();
    task.work_evaluations = Some(0);
    assert!(task.validate().is_err(), "unknown effort is not zero");
    let mut zero = dock_task(2);
    zero.attempts[0].spent_evaluations = Some(0);
    zero.attempts[1].spent_evaluations = Some(0);
    zero.work_evaluations = Some(0);
    zero.validate().unwrap();
}

#[test]
fn non_completed_tasks_retain_nothing_and_rejection_may_have_no_attempt() {
    let no_pose = TaskRecord {
        status: TaskStatus::NoValidPose,
        retained_count: 0,
        rank_scopes: vec![],
        attempts: vec![AttemptRecord {
            attempt_id: attempt_id("t1", 0),
            retry_ordinal: 0,
            status: AttemptStatus::Succeeded,
            spent_evaluations: Some(10),
            execution_identity_id: None,
        }],
        work_evaluations: Some(10),
        ..dock_task(0)
    };
    validate_task_poses(&no_pose, &[]).unwrap();
    let rejected = TaskRecord {
        status: TaskStatus::Rejected,
        retained_count: 0,
        rank_scopes: vec![],
        attempts: vec![],
        work_evaluations: None,
        execution_identity_id: None,
        ..dock_task(0)
    };
    validate_task_poses(&rejected, &[]).unwrap();
    // A failed task cannot have produced a final ranked pose.
    let failed = TaskRecord {
        status: TaskStatus::ExecutionFailed,
        retained_count: 0,
        rank_scopes: vec![],
        attempts: vec![AttemptRecord {
            attempt_id: attempt_id("t1", 0),
            retry_ordinal: 0,
            status: AttemptStatus::Failed,
            spent_evaluations: None,
            execution_identity_id: None,
        }],
        work_evaluations: None,
        ..dock_task(0)
    };
    validate_task_poses(&failed, &[]).unwrap();
    let a0 = attempt_id("t1", 0);
    assert!(validate_task_poses(&failed, &[pose("t1", &a0, 0, Some(1), -1.0)]).is_err());
    let mut retained = failed.clone();
    retained.retained_count = 1;
    assert!(retained.validate().is_err());
}

#[test]
fn score_only_and_minimize_never_fabricate_a_dock_rank() {
    for operation in [Operation::ScoreOnly, Operation::Minimize] {
        let a0 = attempt_id("t1", 0);
        let task = TaskRecord {
            operation,
            requested_modes: 1,
            retained_count: 1,
            rank_scopes: vec![],
            attempts: vec![AttemptRecord {
                attempt_id: a0.clone(),
                retry_ordinal: 0,
                status: AttemptStatus::Succeeded,
                spent_evaluations: Some(1),
                execution_identity_id: None,
            }],
            work_evaluations: Some(1),
            ..dock_task(1)
        };
        let mut input = pose("t1", &a0, 0, None, -4.0);
        input.role = PoseRole::InputEvaluated;
        input.stage = CoordinateStage::Input;
        input.pose_id = pose_id("run", "t1", &a0, 0, CoordinateStage::Input).unwrap();
        input.evaluations[0].geometry_id = Some(input.pose_id.clone());
        validate_task_poses(&task, &[input.clone()]).unwrap();
        assert_eq!(input.rank, None, "unranked is null, not zero");
        let mut ranked = input.clone();
        ranked.rank = Some(1);
        ranked.rank_scope_id = Some("scope-final".into());
        assert!(
            validate_task_poses(&task, &[ranked]).is_err(),
            "{operation:?} rank"
        );
        let mut with_scope = task.clone();
        with_scope.rank_scopes = vec![scope(
            RankScopeKind::TaskFinal,
            true,
            TiePolicy::StableOrdinal,
            ScoreDirection::LowerIsBetter,
        )];
        assert!(with_scope.validate().is_err(), "{operation:?} scope");
    }
}

#[test]
fn pose_records_are_lossless_and_check_lineage() {
    let a = attempt_id("t1", 1);
    let mut p = pose("t1", &a, 0, Some(1), -9.0);
    p.coordinates_xyz = vec![-0.0, f64::from_bits(1), f64::MAX, -1.5, 0.0, 2.0];
    let before: Vec<u64> = p.coordinates_xyz.iter().map(|c| c.to_bits()).collect();
    let kept = p.checked().unwrap();
    let after: Vec<u64> = kept.coordinates_xyz.iter().map(|c| c.to_bits()).collect();
    assert_eq!(before, after, "stored bits are never normalized");
    let bad = |mutate: &dyn Fn(&mut PoseRecord)| {
        let mut q = pose("t1", &a, 0, Some(1), -9.0);
        mutate(&mut q);
        assert!(q.validate().is_err());
    };
    bad(&|q| {
        q.coordinates_xyz.pop();
    });
    bad(&|q| q.coordinates_xyz[2] = f64::NAN);
    bad(&|q| q.atom_count = 0);
    bad(&|q| q.rank = Some(0));
    bad(&|q| q.source_rank = Some(0));
    bad(&|q| q.rank_scope_id = None); // a rank needs its scope
    bad(&|q| {
        q.rank = None; // a scope without a rank
    });
    bad(&|q| q.designated_evaluation = Some(3));
    bad(&|q| q.valid = false); // a final pose is valid
    bad(&|q| q.ligand_conformer_id.clear());
    bad(&|q| q.stage = CoordinateStage::Refined); // refinement keeps its parent
    bad(&|q| {
        q.parent = Some(PoseParent {
            pose_id: q.pose_id.clone(),
            persisted: true,
        })
    });
    // A refinement with a lineage-only parent is valid.
    let mut refined = pose("t1", &a, 0, Some(1), -9.0);
    refined.stage = CoordinateStage::Refined;
    refined.parent = Some(PoseParent {
        pose_id: "sha256:parent".into(),
        persisted: false,
    });
    refined.validate().unwrap();
    // An unranked pose without an evaluation is also valid.
    let mut bare = pose("t1", &a, 0, None, 0.0);
    bare.evaluations.clear();
    bare.designated_evaluation = None;
    bare.rank_scope_id = None;
    bare.validate().unwrap();
    assert!(bare.flat_projection().is_none());
}

// ------------------------------------------------------------------- chunks

fn chunk() -> ChunkRows {
    let poses = good_poses();
    let mut task = dock_task(2);
    task.rank_scopes[0].comparison_group_id =
        comparison_group_id(&poses[0].evaluations[0], "state-lig", "receptor").unwrap();
    ChunkRows {
        molecules: vec![
            MoleculeRef {
                molecule_id: "m-lig".into(),
                chemical_state_id: "state-lig".into(),
                atom_count: 2,
            },
            MoleculeRef {
                molecule_id: "m-rec".into(),
                chemical_state_id: "state-rec".into(),
                atom_count: 5,
            },
        ],
        conformers: vec![
            ConformerRef {
                conformer_id: "lc".into(),
                molecule_id: "m-lig".into(),
                frame_id: "receptor".into(),
                atom_count: 2,
            },
            ConformerRef {
                conformer_id: "rc".into(),
                molecule_id: "m-rec".into(),
                frame_id: "receptor".into(),
                atom_count: 5,
            },
        ],
        tasks: vec![task],
        poses,
    }
}

#[test]
fn chunk_foreign_keys_and_counts_are_checked_locally() {
    validate_chunk(&chunk()).unwrap();
    validate_chunk(&ChunkRows::default()).unwrap();
    let bad = |mutate: &dyn Fn(&mut ChunkRows)| {
        let mut c = chunk();
        mutate(&mut c);
        assert!(validate_chunk(&c).is_err());
    };
    bad(&|c| {
        c.conformers.remove(1); // actual receptor reference missing
    });
    bad(&|c| c.conformers[0].atom_count = 3); // vs molecule
    bad(&|c| c.poses[0].atom_count = 3); // vs conformer
    bad(&|c| c.conformers[1].frame_id = "other".into());
    bad(&|c| c.conformers[0].molecule_id = "missing".into());
    bad(&|c| {
        let dup = c.conformers[0].clone();
        c.conformers.push(dup);
    });
    bad(&|c| {
        let dup = c.molecules[0].clone();
        c.molecules.push(dup);
    });
    bad(&|c| c.tasks.clear()); // poses of a task that is not in the chunk
    bad(&|c| {
        c.poses.pop();
    });
    // Codex review regressions: persisted parent FK, canonical pose_id, geometry association,
    // rank-scope comparability, and registered score term/unit validation.
    bad(&|c| {
        c.poses[0].parent = Some(PoseParent {
            pose_id: "sha256:missing-persisted-parent".into(),
            persisted: true,
        });
    });
    bad(&|c| {
        c.poses[0].pose_id = "sha256:forged".into();
    });
    bad(&|c| {
        c.poses[0].evaluations[0].geometry_id = Some("sha256:other-pose".into());
    });
    bad(&|c| {
        c.poses[0].evaluations[0].geometry_association = GeometryAssociation::StoredParent;
    });
    bad(&|c| {
        c.poses[1].evaluations[0].profile_id = "ad4".into();
    });
    bad(&|c| {
        c.poses[1].evaluations[0].stage = ScoreStage::Search;
    });
    bad(&|c| {
        c.poses[1].evaluations[0].components[0].unit = "radian".into();
    });
    bad(&|c| {
        c.poses[1].evaluations[0].components[0].term_id = "unregistered_term".into();
    });
    // 1. Cross-ligand ranking inside the same RankScope fails even when atom_count matches.
    bad(&|c| {
        c.molecules.push(MoleculeRef {
            molecule_id: "m-lig-2".into(),
            chemical_state_id: "state-lig-2".into(),
            atom_count: 2,
        });
        c.conformers.push(ConformerRef {
            conformer_id: "lc-2".into(),
            molecule_id: "m-lig-2".into(),
            frame_id: "receptor".into(),
            atom_count: 2,
        });
        c.poses[1].ligand_conformer_id = "lc-2".into();
    });
    // 2. Persisted historical/candidate parent coexists cleanly with requested_modes=1 retained_count=1.
    let a = attempt_id("t1", 1);
    let parent_id = pose_id("run", "t1", &a, 0, CoordinateStage::Search).unwrap();
    let mut parent_eval = evaluation(Some(-7.0));
    parent_eval.stage = ScoreStage::Search;
    parent_eval.geometry_id = Some(parent_id.clone());
    let parent_pose = PoseRecord {
        pose_id: parent_id.clone(),
        task_id: "t1".into(),
        attempt_id: a.clone(),
        candidate_id: 0,
        parent: None,
        role: PoseRole::Candidate,
        stage: CoordinateStage::Search,
        ligand_conformer_id: "lc".into(),
        receptor_conformer_id: "rc".into(),
        frame_id: "receptor".into(),
        atom_count: 2,
        coordinates_xyz: vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        rank: None,
        rank_scope_id: None,
        source_rank: None,
        evaluations: vec![parent_eval],
        designated_evaluation: Some(0),
        valid: true,
        validity_status: "ok".into(),
    };
    let mut final_pose = pose("t1", &a, 0, Some(1), -9.0);
    final_pose.stage = CoordinateStage::Final;
    final_pose.parent = Some(PoseParent {
        pose_id: parent_id.clone(),
        persisted: true,
    });
    let mut stored_parent_eval = evaluation(Some(-7.0));
    stored_parent_eval.stage = ScoreStage::Search;
    stored_parent_eval.geometry_association = GeometryAssociation::StoredParent;
    stored_parent_eval.geometry_id = Some(parent_id);
    final_pose.evaluations.push(stored_parent_eval);
    let mut single_mode_chunk = chunk();
    single_mode_chunk.tasks[0].requested_modes = 1;
    single_mode_chunk.tasks[0].retained_count = 1;
    single_mode_chunk.poses = vec![parent_pose, final_pose];
    validate_chunk(&single_mode_chunk).unwrap();
    // 3. Vina dimensionless/count reporting terms validate with their exact registered units.
    let mut vina_eval = evaluation(Some(-8.2));
    vina_eval.components.extend([
        ScoreComponent::measured("conformational_divisor", "dimensionless", 1.174).unwrap(),
        ScoreComponent::measured("rotational_weight", "dimensionless", 0.05846).unwrap(),
        ScoreComponent::measured("vina_effective_torsions", "count", 3.0).unwrap(),
        ScoreComponent::measured("active_torsion_count", "count", 3.0).unwrap(),
        ScoreComponent::measured("reported_torsdof", "count", 2.0).unwrap(),
    ]);
    vina_eval.validate().unwrap();
    // 5. Canonical comparison_group_id is required and tracks MoleculeRef.chemical_state_id.
    let mut noncanonical = chunk();
    noncanonical.tasks[0].rank_scopes[0].comparison_group_id = "group".into();
    assert!(validate_chunk(&noncanonical).is_err());
    let mut wrong_chem = chunk();
    wrong_chem.molecules[0].chemical_state_id = "state-other".into();
    assert!(validate_chunk(&wrong_chem).is_err());
    // 6. Cyclic, cross-task, and cross-ligand persisted parents fail validate_chunk.
    bad(&|c| {
        let p0 = c.poses[0].pose_id.clone();
        let p1 = c.poses[1].pose_id.clone();
        c.poses[0].parent = Some(PoseParent {
            pose_id: p1,
            persisted: true,
        });
        c.poses[1].parent = Some(PoseParent {
            pose_id: p0,
            persisted: true,
        });
    });
    bad(&|c| {
        let mut t2 = dock_task(1);
        t2.task_id = "t2".into();
        t2.attempts.iter_mut().for_each(|x| {
            x.attempt_id = attempt_id("t2", x.retry_ordinal);
        });
        let foreign_attempt = t2.attempts[1].attempt_id.clone();
        let mut p_foreign = pose("t2", &foreign_attempt, 0, Some(1), -8.5);
        t2.rank_scopes[0].comparison_group_id =
            comparison_group_id(&p_foreign.evaluations[0], "state-lig", "receptor").unwrap();
        p_foreign.parent = Some(PoseParent {
            pose_id: c.poses[0].pose_id.clone(),
            persisted: true,
        });
        c.tasks.push(t2);
        c.poses.push(p_foreign);
    });
    bad(&|c| {
        c.molecules.push(MoleculeRef {
            molecule_id: "m-lig-2".into(),
            chemical_state_id: "state-lig-2".into(),
            atom_count: 2,
        });
        c.conformers.push(ConformerRef {
            conformer_id: "lc-2".into(),
            molecule_id: "m-lig-2".into(),
            frame_id: "receptor".into(),
            atom_count: 2,
        });
        let a2 = attempt_id("t1", 1);
        let parent_id = pose_id("run", "t1", &a2, 5, CoordinateStage::Search).unwrap();
        let mut other_lig_parent = pose("t1", &a2, 5, None, -6.0);
        other_lig_parent.pose_id = parent_id.clone();
        other_lig_parent.role = PoseRole::Candidate;
        other_lig_parent.stage = CoordinateStage::Search;
        other_lig_parent.ligand_conformer_id = "lc-2".into();
        other_lig_parent.rank_scope_id = None;
        other_lig_parent.source_rank = None;
        other_lig_parent.evaluations[0].stage = ScoreStage::Search;
        other_lig_parent.evaluations[0].geometry_id = Some(parent_id.clone());
        c.poses[0].parent = Some(PoseParent {
            pose_id: parent_id,
            persisted: true,
        });
        c.poses.push(other_lig_parent);
    });
}

// ------------------------------------------------- cross-language golden file
//
// `benchmarks/schema/ws28a_schema_v1.json` is the machine-readable schema and
// the golden identity vectors. `benchmarks/tests/test_ws28a_schema.py` recomputes
// every fingerprint and identity from the inventory and the fixture inputs with
// an independent implementation. Regenerate after an intentional schema change
// (a new major/minor) with:
//   cargo test -p fd-core --test ws28a_result_schema regenerate_golden -- --ignored

fn js(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn jopt(s: Option<&str>) -> String {
    s.map_or("null".into(), js)
}

fn bits(v: f64) -> String {
    format!("\"0x{:016x}\"", v.to_bits())
}

fn jopt_bits(v: Option<f64>) -> String {
    v.map_or("null".into(), bits)
}

fn jlist(items: Vec<String>) -> String {
    format!("[{}]", items.join(","))
}

fn field_json(f: &Field) -> String {
    let ty = match f.data_type {
        DataType::Utf8 => js("utf8"),
        DataType::UInt64 => js("uint64"),
        DataType::Int32 => js("int32"),
        DataType::Float64 => js("float64"),
        DataType::Boolean => js("boolean"),
        DataType::Binary => js("binary"),
        DataType::List(item) => format!("{{\"list\":{}}}", field_json(item)),
        DataType::Struct(fields) => {
            format!(
                "{{\"struct\":{}}}",
                jlist(fields.iter().map(field_json).collect())
            )
        }
    };
    format!(
        "{{\"name\":{},\"type\":{},\"nullable\":{},\"unit\":{},\"semantic\":{}}}",
        js(f.name),
        ty,
        f.nullable,
        js(f.unit),
        js(f.semantic)
    )
}

fn atom_json(a: &AtomIdentity) -> String {
    format!(
        "{{\"element\":{},\"atom_name\":{},\"serial\":{},\"formal_charge\":{},\"partial_charge\":{},\"raw_type\":{},\"isotope\":{},\"h_state\":{}}}",
        js(&a.element),
        jopt(a.atom_name.as_deref()),
        a.serial.map_or("null".into(), |v| format!("\"{v}\"")),
        a.formal_charge.map_or("null".into(), |v| v.to_string()),
        jopt_bits(a.partial_charge),
        js(&a.raw_type),
        a.isotope.map_or("null".into(), |v| v.to_string()),
        js(&a.h_state)
    )
}

fn molecule_json(m: &MoleculeIdentity) -> String {
    let bonds = m.bonds.as_ref().map_or("null".into(), |b| {
        jlist(
            b.iter()
                .map(|b| {
                    format!(
                        "{{\"atom_a\":\"{}\",\"atom_b\":\"{}\",\"order\":{},\"stereo\":{}}}",
                        b.atom_a,
                        b.atom_b,
                        js(&b.order),
                        jopt(b.stereo.as_deref())
                    )
                })
                .collect(),
        )
    });
    let torsions = m.torsions.as_ref().map_or("null".into(), |t| {
        jlist(
            t.iter()
                .map(|t| {
                    format!(
                        "{{\"parent_atom\":\"{}\",\"child_atom\":\"{}\",\"moving_atoms\":{}}}",
                        t.parent_atom,
                        t.child_atom,
                        jlist(t.moving_atoms.iter().map(|a| format!("\"{a}\"")).collect())
                    )
                })
                .collect(),
        )
    });
    format!(
        "{{\"role\":{},\"prepared_schema\":{},\"chemical_state_id\":{},\"net_charge\":{},\"hydrogen_policy\":{},\"bond_source\":{},\"atoms\":{},\"bonds\":{},\"torsions\":{}}}",
        js(&m.role),
        js(&m.prepared_schema),
        js(&m.chemical_state_id),
        m.net_charge.map_or("null".into(), |v| v.to_string()),
        js(&m.hydrogen_policy),
        js(&m.bond_source),
        jlist(m.atoms.iter().map(atom_json).collect()),
        bonds,
        torsions
    )
}

/// Primitive vectors as op lists, applied with the public encoder.
fn primitive_cases() -> Vec<(&'static str, &'static str, Vec<Vec<&'static str>>)> {
    vec![
        ("empty", "fd-test", vec![]),
        (
            "unicode",
            "fd-test",
            vec![vec!["str", "h\u{e9}llo \u{2014} C\u{3b1}"], vec!["str", ""]],
        ),
        (
            "framing-a",
            "fd-test",
            vec![vec!["str", "ab"], vec!["str", "c"]],
        ),
        (
            "framing-b",
            "fd-test",
            vec![vec!["str", "a"], vec!["str", "bc"]],
        ),
        (
            "integers",
            "fd-test",
            vec![
                vec!["u64", "0"],
                vec!["u64", "18446744073709551615"],
                vec!["i32", "-2147483648"],
                vec!["i32", "2147483647"],
                vec!["bool", "true"],
                vec!["bool", "false"],
            ],
        ),
        (
            "zero-positive",
            "fd-test",
            vec![vec!["f64", "0x0000000000000000"]],
        ),
        (
            "zero-negative",
            "fd-test",
            vec![vec!["f64", "0x8000000000000000"]],
        ),
        (
            "floats",
            "fd-test",
            vec![
                vec!["f64", "0x3ff8000000000000"],
                vec!["f64", "0x0000000000000001"],
                vec!["f64", "0x7fefffffffffffff"],
                vec!["f64", "0xc002000000000000"],
            ],
        ),
        (
            "option-and-list",
            "fd-test",
            vec![
                vec!["none"],
                vec!["some"],
                vec!["u64", "7"],
                vec!["list", "2"],
                vec!["str", "x"],
                vec!["str", "y"],
            ],
        ),
        (
            "other-domain",
            "fd-test-2",
            vec![vec!["str", "ab"], vec!["str", "c"]],
        ),
    ]
}

fn apply_ops(domain: &str, ops: &[Vec<&str>]) -> CanonicalEncoder {
    let mut e = CanonicalEncoder::new(domain);
    for op in ops {
        match op[0] {
            "str" => e.str(op[1]),
            "u64" => e.u64(op[1].parse().unwrap()),
            "i32" => e.i32(op[1].parse().unwrap()),
            "bool" => e.bool(op[1] == "true"),
            "f64" => e.f64(f64::from_bits(
                u64::from_str_radix(&op[1][2..], 16).unwrap(),
            )),
            "none" => e.none(),
            "some" => e.some(),
            "list" => e.list(op[1].parse().unwrap()),
            other => panic!("unknown op {other}"),
        };
    }
    e
}

fn golden_json() -> String {
    let mut out = String::from("{\n");
    out += &format!(
        "\"schema\":{{\"name\":{},\"major\":{},\"minor\":{},\"unit_convention\":{}}},\n",
        js(SCHEMA_NAME),
        SCHEMA_MAJOR,
        SCHEMA_MINOR,
        js(UNIT_CONVENTION)
    );
    let mut fingerprints: Vec<String> = TableKind::ALL
        .iter()
        .map(|k| format!("{}:{}", js(k.as_str()), js(&schema_fingerprint(*k))))
        .collect();
    fingerprints.push(format!("\"registry\":{}", js(&registry_fingerprint())));
    out += &format!("\"fingerprints\":{{{}}},\n", fingerprints.join(","));
    let tables: Vec<String> = TableKind::ALL
        .iter()
        .map(|k| {
            let t = table(*k);
            format!(
                "{}:{{\"key\":{},\"fields\":{}}}",
                js(k.as_str()),
                jlist(t.key.iter().map(|k| js(k)).collect()),
                jlist(t.fields.iter().map(field_json).collect())
            )
        })
        .collect();
    out += &format!("\"tables\":{{\n{}\n}},\n", tables.join(",\n"));

    let primitives: Vec<String> = primitive_cases()
        .into_iter()
        .map(|(name, domain, ops)| {
            let e = apply_ops(domain, &ops);
            let ops_json = jlist(
                ops.iter()
                    .map(|op| jlist(op.iter().map(|s| js(s)).collect()))
                    .collect(),
            );
            format!(
                "{{\"name\":{},\"domain\":{},\"ops\":{},\"sha256\":{},\"fnv64\":{}}}",
                js(name),
                js(domain),
                ops_json,
                js(&e.finish_sha256().unwrap()),
                js(&e.finish_fnv64().unwrap())
            )
        })
        .collect();
    out += &format!("\"primitive_vectors\":[\n{}\n],\n", primitives.join(",\n"));

    let base = molecule();
    let mut variants: Vec<(&str, MoleculeIdentity)> = vec![("base", base.clone())];
    let mut v = base.clone();
    v.atoms.swap(0, 1);
    variants.push(("atom-order", v));
    let mut v = base.clone();
    v.chemical_state_id = "protonation:pH5.0;tautomer:1".into();
    variants.push(("protonation", v));
    let mut v = base.clone();
    v.atoms[1].formal_charge = Some(-1);
    variants.push(("formal-charge", v));
    let mut v = base.clone();
    v.atoms[0].formal_charge = None;
    variants.push(("unknown-formal-charge", v));
    let mut v = base.clone();
    v.bonds = None;
    variants.push(("unknown-graph", v));
    let mut v = base.clone();
    v.bonds = Some(vec![]);
    variants.push(("empty-graph", v));
    let mut v = base.clone();
    v.bonds = Some(vec![bond(2, 1, "single"), bond(1, 0, "single")]);
    variants.push(("bond-listing-order", v));
    let mut v = base.clone();
    v.atoms[0].atom_name = Some("C\u{e1}".into());
    variants.push(("unicode-nfc", v));
    let mut v = base.clone();
    v.atoms[0].atom_name = Some("Ca\u{301}".into());
    variants.push(("unicode-nfd", v));
    let molecules: Vec<String> = variants
        .iter()
        .map(|(name, m)| {
            format!(
                "{{\"name\":{},\"identity\":{},\"id\":{}}}",
                js(name),
                molecule_json(m),
                js(&molecule_id(m).unwrap())
            )
        })
        .collect();
    out += &format!("\"molecule_vectors\":[\n{}\n],\n", molecules.join(",\n"));

    let mid = molecule_id(&base).unwrap();
    let xyz: [f64; 9] = [0.0, 1.5, -2.25, 3.0, 0.5, 0.125, -1.0, 2.0, 0.75];
    let mut negative = xyz;
    negative[0] = -0.0;
    let mut nudged = xyz;
    nudged[1] = f64::from_bits(xyz[1].to_bits() + 1);
    let conformers: Vec<String> = [
        ("base", "receptor", xyz),
        ("negative-zero", "receptor", negative),
        ("one-ulp", "receptor", nudged),
        ("other-frame", "ligand-local", xyz),
    ]
    .iter()
    .map(|(name, frame, c)| {
        format!(
            "{{\"name\":{},\"molecule_id\":{},\"frame_id\":{},\"atom_count\":\"3\",\"coordinates\":{},\"id\":{}}}",
            js(name),
            js(&mid),
            js(frame),
            jlist(c.iter().map(|v| bits(*v)).collect()),
            js(&conformer_id(&mid, frame, 3, c).unwrap())
        )
    })
    .collect();
    out += &format!("\"conformer_vectors\":[\n{}\n],\n", conformers.join(",\n"));

    let request_json = |r: &RequestIdentity| {
        format!(
            "{{\"operation\":{},\"profile_id\":{},\"profile_version\":{},\"parameter_digest\":{},\"evaluation_mode\":{},\"requested_precision\":{},\"seed\":{},\"input_ligand_id\":{},\"input_receptor_ids\":{},\"policy\":{}}}",
            js(r.operation.as_str()),
            js(&r.scorer.profile_id),
            js(&r.scorer.profile_version),
            js(&r.scorer.parameter_digest),
            js(r.scorer.evaluation_mode.as_str()),
            js(r.scorer.requested_precision.as_str()),
            r.seed.map_or("null".into(), |s| format!("\"{s}\"")),
            js(&r.input_ligand_id),
            jlist(r.input_receptor_ids.iter().map(|s| js(s)).collect()),
            jlist(
                r.policy
                    .iter()
                    .map(|(k, v)| jlist(vec![js(k), js(v)]))
                    .collect()
            )
        )
    };
    let base_request = request();
    let mut reordered = base_request.clone();
    reordered.input_receptor_ids.reverse();
    let mut reseeded = base_request.clone();
    reseeded.seed = Some(8);
    let mut no_seed = base_request.clone();
    no_seed.seed = None;
    let requests: Vec<String> = [
        ("base", &base_request),
        ("receptor-order", &reordered),
        ("seed", &reseeded),
        ("no-seed", &no_seed),
    ]
    .iter()
    .map(|(name, r)| {
        format!(
            "{{\"name\":{},\"request\":{},\"digest\":{}}}",
            js(name),
            request_json(r),
            js(&request_digest(r).unwrap())
        )
    })
    .collect();
    out += &format!("\"request_vectors\":[\n{}\n],\n", requests.join(",\n"));

    let execution_json = |x: &ObservedExecution| {
        format!(
            "{{\"backend\":{},\"device_name\":{},\"driver_version\":{},\"kernel_digest\":{},\"binary_version\":{},\"observed_precision\":{},\"rng_policy\":{}}}",
            js(&x.backend),
            jopt(x.device_name.as_deref()),
            jopt(x.driver_version.as_deref()),
            jopt(x.kernel_digest.as_deref()),
            js(&x.binary_version),
            js(x.observed_precision.as_str()),
            js(&x.rng_policy)
        )
    };
    let mut gpu = execution();
    gpu.backend = "cuda".into();
    gpu.device_name = Some("NVIDIA RTX".into());
    gpu.driver_version = Some("580".into());
    gpu.kernel_digest = Some("sha256:ptx".into());
    gpu.observed_precision = Precision::Fp32;
    let executions: Vec<String> = [("cpu", execution()), ("gpu", gpu)]
        .iter()
        .map(|(name, x)| {
            format!(
                "{{\"name\":{},\"execution\":{},\"id\":{}}}",
                js(name),
                execution_json(x),
                js(&execution_identity(x).unwrap())
            )
        })
        .collect();
    out += &format!("\"execution_vectors\":[\n{}\n],\n", executions.join(",\n"));

    let a0 = attempt_id("task-1", 0);
    let poses: Vec<String> = [
        ("search", CoordinateStage::Search, 3u64),
        ("refined", CoordinateStage::Refined, 3),
        ("other-candidate", CoordinateStage::Search, 4),
    ]
    .iter()
    .map(|(name, stage, candidate)| {
        format!(
            "{{\"name\":{},\"run_id\":\"run\",\"task_id\":\"task-1\",\"attempt_id\":{},\"candidate_id\":\"{}\",\"stage\":{},\"id\":{}}}",
            js(name),
            js(&a0),
            candidate,
            js(stage.as_str()),
            js(&pose_id("run", "task-1", &a0, *candidate, *stage).unwrap())
        )
    })
    .collect();
    out += &format!("\"pose_id_vectors\":[\n{}\n]\n}}\n", poses.join(",\n"));
    out
}

fn golden_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/schema/ws28a_schema_v1.json")
}

#[test]
fn golden_file_matches_the_live_registry_and_identities() {
    let expected = golden_json();
    let found = std::fs::read_to_string(golden_path()).expect("golden file present");
    assert!(
        found == expected,
        "benchmarks/schema/ws28a_schema_v1.json is stale; regenerate it after an intentional schema change"
    );
    // The documented signed-zero policy is visible in the vectors.
    assert!(expected.contains("zero-negative"));
    let (positive, negative) = (
        apply_ops("fd-test", &[vec!["f64", "0x0000000000000000"]]),
        apply_ops("fd-test", &[vec!["f64", "0x8000000000000000"]]),
    );
    assert_eq!(positive.finish_sha256(), negative.finish_sha256());
    // Length framing: ("ab","c") and ("a","bc") differ.
    assert_ne!(
        apply_ops("fd-test", &[vec!["str", "ab"], vec!["str", "c"]]).finish_sha256(),
        apply_ops("fd-test", &[vec!["str", "a"], vec!["str", "bc"]]).finish_sha256()
    );
    // Domain separation.
    assert_ne!(
        apply_ops("fd-test", &[vec!["str", "ab"]]).finish_sha256(),
        apply_ops("fd-test-2", &[vec!["str", "ab"]]).finish_sha256()
    );
    // A non-finite value is an error, not a hash.
    let mut e = CanonicalEncoder::new("fd-test");
    e.f64(f64::NAN);
    assert!(e.finish_sha256().is_err() && e.finish_fnv64().is_err());
}

#[test]
#[ignore = "rewrites benchmarks/schema/ws28a_schema_v1.json"]
fn regenerate_golden() {
    std::fs::write(golden_path(), golden_json()).unwrap();
}
