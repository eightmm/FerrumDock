// The screen driver, not the overlap entry point of the same name.
use super::super::drive;
use super::*;
use crate::scratch::Scratch;

const TASKS: usize = 7;

struct Fixture {
    scratch: Scratch,
    _guard: std::sync::MutexGuard<'static, ()>,
}

/// Seven packed rigid ligands against one receptor.
fn fixture(name: &str) -> Fixture {
    let guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new(name);
    let dir = &scratch.0;
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    fs::copy(
        source.join("rigid_ligand.pdbqt"),
        dir.join("rigid_ligand.pdbqt"),
    )
    .unwrap();
    for name in ["mini_receptor.fdmol", "mini_receptor.pdbqt"] {
        fs::copy(source.join(name), dir.join(name)).unwrap();
    }
    let mut list = String::new();
    for row in 0..TASKS {
        fs::copy(
            source.join("rigid_ligand.fdmol"),
            dir.join(format!("l{row}.fdmol")),
        )
        .unwrap();
        list.push_str(&format!("l{row}.fdmol\n"));
    }
    fs::write(dir.join("list"), list).unwrap();
    let args = [
        "build",
        "--fdmol-list",
        dir.join("list").to_str().unwrap(),
        "--out",
        dir.join("library").to_str().unwrap(),
    ]
    .map(str::to_owned);
    assert!(crate::prepared_library::run(&args).is_ok());
    let fixture = Fixture {
        scratch,
        _guard: guard,
    };
    fixture.manifest("tasks.json", |_| entry_box());
    fixture
}

fn entry_box() -> (&'static str, String) {
    (
        "mini_receptor.fdmol",
        r#""box":{"center":[0,0,0],"size":[24,24,24]}"#.to_owned(),
    )
}

impl Fixture {
    fn path(&self, name: &str) -> String {
        self.scratch.0.join(name).to_str().unwrap().to_owned()
    }

    fn manifest(&self, name: &str, entry: impl Fn(usize) -> (&'static str, String)) {
        let rows: Vec<_> = (0..TASKS)
            .map(|row| {
                let (receptor, search_box) = entry(row);
                format!(
                    r#"{{"task_id":"t{row}","ligand_row":{row},"receptor":"{receptor}",{search_box}}}"#
                )
            })
            .collect();
        fs::write(self.path(name), format!("[{}]", rows.join(","))).unwrap();
    }

    fn args(&self, out: &str, extra: &[&str]) -> Vec<String> {
        let mut args: Vec<String> = [
            "--manifest",
            &self.path("tasks.json"),
            "--out-dir",
            &self.path(out),
            "--ligand-library",
            &self.path("library"),
            "--resume",
            "--cpu-threads",
            "1",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "2",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--spacing",
            "1.0",
            "--max-inflight",
            "4",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        args
    }

    /// The journaled state `run` hands to the driver.
    fn journaled(&self, out: &str, extra: &[&str]) -> (ScreenArgs, Vec<TaskDef>) {
        let mut cfg = parse_args(&self.args(out, extra)).unwrap();
        let text = fs::read_to_string(&cfg.manifest).unwrap();
        let mut tasks = parse_manifest(&text, &self.scratch.0, &cfg).unwrap();
        let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
        let expected: Vec<_> = tasks.iter().map(|t| (t.ordinal, t.id.as_str())).collect();
        let journal = journal::Journal::open(Path::new(&cfg.out_dir), &plan, &expected).unwrap();
        for task in &mut tasks {
            task.journal_attempt = 1;
            task.dock.out_dir = journal
                .stage_path(task.ordinal, 1)
                .to_string_lossy()
                .into_owned();
        }
        if cfg.db_requested {
            cfg.result_db = Some(result_db::resume(&journal, &Default::default()).unwrap());
        }
        cfg.journal = Some(Arc::new(Mutex::new(journal)));
        (cfg, tasks)
    }

    /// Peak is meaningful only within a single invocation. A retry adds a
    /// new intent without a commit for the interrupted attempt.
    fn ledger(&self, out: &str) -> (usize, usize, usize) {
        self.ledger_since(out, "")
    }

    fn ledger_since(&self, out: &str, prefix: &str) -> (usize, usize, usize) {
        let text = fs::read_to_string(self.scratch.0.join(out).join("journal.jsonl")).unwrap();
        let text = text
            .strip_prefix(prefix)
            .expect("changed durable journal prefix");
        let (mut intents, mut commits, mut peak) = (0, 0, 0);
        for line in text.lines() {
            intents += usize::from(line.contains(r#""kind":"intent""#));
            commits += usize::from(
                line.contains(r#""kind":"committed""#) || line.contains(r#""kind":"db_commit""#),
            );
            assert!(commits <= intents, "commit without an intent in {out}");
            peak = peak.max(intents - commits);
        }
        (intents, commits, peak)
    }

    /// The batch summary without its timing columns.
    fn summary(&self, out: &str) -> Vec<Vec<String>> {
        let text = fs::read_to_string(self.scratch.0.join(out).join("batch_summary.tsv")).unwrap();
        let header: Vec<_> = text.lines().next().unwrap().split('\t').collect();
        text.lines()
            .map(|line| {
                line.split('\t')
                    .zip(&header)
                    .filter(|(_, name)| !name.ends_with("_ms"))
                    .map(|(value, _)| value.to_owned())
                    .collect()
            })
            .collect()
    }
}

#[test]
fn overlap_scope_is_refused_before_any_output() {
    let f = fixture("fd-overlap-scope");
    let refuse = |args: Vec<String>, text: &str| {
        let error = parse_args(&args).err().expect(text);
        assert!(error.1.contains(text), "{error:?}");
    };
    let without = |flag: &str, values: usize| {
        let mut args = f.args("out", &["--verify-overlap", "2"]);
        let at = args.iter().position(|a| a == flag).unwrap();
        args.drain(at..=at + values);
        args
    };
    refuse(without("--resume", 0), "requires --resume");
    refuse(without("--ligand-library", 1), "requires --ligand-library");
    for (extra, text) in [
        (&["--verify-overlap", "4"][..], "below --max-inflight"),
        (&["--verify-overlap", "0"][..], "--verify-overlap"),
        (
            &["--verify-overlap", "2", "--prep-prefetch"][..],
            "conflicts with --prep-prefetch",
        ),
        (
            &[
                "--verify-overlap",
                "2",
                "--backend",
                "cuda",
                "--devices",
                "0,1",
            ][..],
            "only one device",
        ),
        (
            &[
                "--verify-overlap",
                "2",
                "--shard-index",
                "0",
                "--shard-count",
                "2",
            ][..],
            "without shards",
        ),
    ] {
        refuse(f.args("out", extra), text);
    }
    let mut wide = f.args("out", &["--verify-overlap", "16"]);
    let at = wide.iter().position(|a| a == "--max-inflight").unwrap() + 1;
    wide[at] = "32".into();
    assert_eq!(parse_args(&wide).unwrap().verify_overlap, Some(16));
    wide[at] = "33".into();
    refuse(wide, "at most 32");

    // A second spelling of the receptor is another receptor: fail closed.
    f.manifest("tasks.json", |row| {
        let (receptor, search_box) = entry_box();
        let other = "mini_receptor_copy.fdmol";
        (if row == 5 { other } else { receptor }, search_box)
    });
    let error = run(&f.args("out", &["--verify-overlap", "2"])).unwrap_err();
    assert!(error.1.contains("one common receptor"), "{error:?}");
    assert!(!f.scratch.0.join("out").exists());
}

fn interleaved(f: &Fixture) {
    let paths = ["a.fdmol", "b.fdmol", "c.fdmol", "d.fdmol"];
    let source = fs::read_to_string(f.path("mini_receptor.fdmol")).unwrap();
    for name in paths {
        let companion = name.replace("fdmol", "pdbqt");
        fs::copy(f.path("mini_receptor.pdbqt"), f.path(&companion)).unwrap();
        fs::write(
            f.path(name),
            source
                .replace("mini_receptor.pdbqt", &companion)
                .replace("synthetic-mini-receptor", name),
        )
        .unwrap();
    }
    f.manifest("tasks.json", |row| {
        let index = row % paths.len();
        (
            paths[index],
            format!(r#""box":{{"center":[{index},0,0],"size":[24,24,24]}}"#),
        )
    });
}

const MULTI: [&str; 4] = ["--verify-overlap", "2", "--verify-overlap-receptors", "4"];

#[test]
fn overlap_interleaved_paths_require_explicit_bounds_and_recheck_each_pin() {
    let f = fixture("fd-overlap-multi-pins");
    interleaved(&f);
    let (cfg, tasks) = f.journaled("pins", &MULTI);
    for task in &tasks {
        screen_journal::verify_pinned_inputs(task, &cfg.recovery_profile).unwrap();
    }
    for name in ["c.fdmol", "c.pdbqt"] {
        let original = fs::read(f.path(name)).unwrap();
        let mut changed = original.clone();
        changed[0] ^= 1;
        fs::write(f.path(name), changed).unwrap();
        for (i, task) in tasks.iter().enumerate() {
            assert_eq!(
                screen_journal::verify_pinned_inputs(task, &cfg.recovery_profile).is_err(),
                i % 4 == 2
            );
        }
        fs::write(f.path(name), original).unwrap();
    }
    for args in [
        vec!["--verify-overlap-receptors", "4"],
        vec!["--verify-overlap", "2", "--verify-overlap-receptors", "5"],
        vec!["--verify-overlap", "2", "--verify-overlap-receptors", "3"],
    ] {
        assert!(run(&f.args("reject", &args)).is_err());
        assert!(!f.scratch.0.join("reject").exists());
    }
    f.manifest("tasks.json", |i| {
        (
            [
                "a.fdmol",
                "b.fdmol",
                "c.fdmol",
                "d.fdmol",
                "mini_receptor.fdmol",
            ][i % 5],
            entry_box().1,
        )
    });
    assert!(run(&f.args("reject", &MULTI))
        .unwrap_err()
        .1
        .contains("receptor paths"));
    assert!(!f.scratch.0.join("reject").exists());
}

#[test]
fn overlap_interleaved_reuse_is_weak_and_reauthenticates_live_entries() {
    use std::sync::Arc;
    let f = fixture("fd-overlap-multi-weak");
    interleaved(&f);
    let (_, tasks) = f.journaled("weak", &MULTI);
    let paths = check_scope(tasks.iter(), 4).unwrap();
    let mut slots = ReuseSlots::new(paths, Default::default());
    let mut load = |i: usize| {
        let task = &tasks[i];
        slots
            .for_task(task)
            .unwrap()
            .receptor
            .load_pinned(
                std::path::Path::new(&task.dock.receptor_path),
                &task.pins.as_ref().unwrap().receptor,
            )
            .map(|(mol, _)| mol)
    };
    let live: Vec<_> = (0..4).map(|i| load(i).unwrap()).collect();
    for i in 4..TASKS {
        assert!(Arc::ptr_eq(&live[i % 4], &load(i).unwrap()));
    }
    let weak = Arc::downgrade(&live[2]);
    for name in ["c.fdmol", "c.pdbqt"] {
        let bytes = fs::read(f.path(name)).unwrap();
        let mut changed = bytes.clone();
        changed[0] ^= 1;
        fs::write(f.path(name), changed).unwrap();
        assert!(load(6).is_err());
        assert!(Arc::ptr_eq(&live[0], &load(4).unwrap()));
        fs::write(f.path(name), bytes).unwrap();
        assert!(Arc::ptr_eq(&live[2], &load(6).unwrap()));
    }
    drop(live);
    assert!(weak.upgrade().is_none());
    assert!(!weak.ptr_eq(&Arc::downgrade(&load(6).unwrap())));
}

#[test]
fn overlap_interleaved_recovery_matches_inline_and_preserves_credits() {
    let f = fixture("fd-overlap-multi-recovery");
    interleaved(&f);
    for (label, db) in [("files", false), ("db", true)] {
        let mut options = vec![
            "--output-worker",
            "--profile-stages",
            "--grid-cache-entries",
            "2",
        ];
        if db {
            options.push("--result-db");
        }
        let inline = format!("{label}-inline");
        let resumed = format!("{label}-recover");
        run(&f.args(&inline, &options)).unwrap();
        options.extend(MULTI);
        let fresh = format!("{label}-fresh");
        run(&f.args(&fresh, &options)).unwrap();
        let (intents, commits, peak) = f.ledger(&fresh);
        assert_eq!((intents, commits), (TASKS, TASKS));
        assert!(peak <= 4);
        let args = f.args(&resumed, &options);
        journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
        let err = run(&args).unwrap_err();
        assert!(err.1.contains("after_commit"), "{err:?}");
        assert!(f.ledger(&resumed).2 <= 4);
        run(&args).unwrap();
        assert_eq!(f.ledger(&resumed).1, TASKS);
        // Cache warmth depends on wave width and is lost on restart.
        let science = |out: &str| {
            let mut rows = f.summary(out);
            let col = rows[0].iter().position(|s| s == "grid_cache").unwrap();
            for row in &mut rows {
                row.remove(col);
            }
            rows
        };
        assert_eq!(science(&inline), science(&fresh));
        assert_eq!(science(&inline), science(&resumed));
        if !db {
            for i in 0..TASKS {
                for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
                    let read =
                        |out: &str| fs::read(f.path(&format!("{out}/tasks/t{i}/{name}"))).unwrap();
                    assert_eq!(read(&inline), read(&fresh));
                    assert_eq!(read(&inline), read(&resumed));
                }
            }
        }
    }
}

#[test]
fn refill_before_observe_respects_writer_and_slot_limits() {
    assert_eq!(refill_window(2, 4, 4, 1, 0), 3);
    assert_eq!(refill_window(2, 4, 4, 1, 1), 2);
    assert_eq!(refill_window(16, 32, 32, 7, 0), 23);
    assert_eq!(refill_window(24, 32, 32, 7, 0), 31);
    assert_eq!(refill_window(24, 32, 32, 7, 4), 27);
    assert_eq!(refill_window(24, 32, 32, 7, 8), 24);
    assert_eq!(refill_window(24, 26, 32, 7, 0), 26);
    assert_eq!(refill_window(24, 16, 32, 7, 0), 24);
    assert_eq!(refill_window(24, 32, 32, 0, 0), 24);
}

#[test]
fn refill_before_observe_is_opt_in_and_changes_replay_identity() {
    let f = fixture("fd-overlap-refill");
    let base = [
        "--backend",
        "cuda",
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
        "--reuse-workspaces",
        "--result-db",
        "--verify-overlap",
        "2",
    ];
    let flag = "--refill-before-observe";
    let enabled = [&base[..], &[flag]].concat();
    let digest = |args: &[&str]| {
        let cfg = parse_args(&f.args("out", args)).unwrap();
        assert_eq!(cfg.refill_before_observe, args.contains(&flag));
        let text = fs::read_to_string(&cfg.manifest).unwrap();
        let mut tasks = parse_manifest(&text, &f.scratch.0, &cfg).unwrap();
        screen_journal::plan(&cfg, &mut tasks).unwrap().digest
    };
    assert_ne!(digest(&base), digest(&enabled));
    for extra in [
        flag,
        "--dynamic-slots",
        "--staged-opt00-workspace",
        "--ragged-mc",
    ] {
        assert!(parse_args(&f.args("out", &[&enabled[..], &[extra]].concat())).is_err());
    }
    for missing in [
        "--result-db",
        "--reuse-workspaces",
        "--ordered-pair-gradients",
    ] {
        let args: Vec<_> = enabled.iter().copied().filter(|x| *x != missing).collect();
        assert!(parse_args(&f.args("out", &args)).is_err());
    }
    let implicit: Vec<_> = enabled
        .iter()
        .copied()
        .filter(|a| *a != "--resident-mc")
        .collect();
    let no_overlap: Vec<_> = enabled
        .iter()
        .copied()
        .filter(|a| !matches!(*a, "--verify-overlap" | "2"))
        .collect();
    for invalid in [
        no_overlap,
        [&implicit[..], &["--init-sampler", "halton"]].concat(),
        [&implicit[..], &["--policy-preset", "resident-wide@1"]].concat(),
        [&enabled[..], &["--scoring", "vinardo"]].concat(),
    ] {
        let err = parse_args(&f.args("out", &invalid)).err().unwrap();
        assert_eq!(err.0, 2);
        assert!(
            err.1.contains("--refill-before-observe requires"),
            "{err:?}"
        );
    }
    let mut no_spare = f.args("out", &enabled);
    let inflight = no_spare.iter().position(|s| s == "--max-inflight").unwrap();
    no_spare[inflight + 1] = "18".into(); // depth 2, default 16 streams
    let err = parse_args(&no_spare).err().unwrap();
    assert!(err.1.contains("minus verify-overlap"), "{err:?}");
    let mut wider = no_spare;
    wider[inflight + 1] = "32".into();
    wider.extend(["--resident-streams".into(), "32".into()]);
    assert!(parse_args(&wider).unwrap().refill_before_observe);
    *wider.last_mut().unwrap() = "16".into();
    let err = parse_args(&wider).err().unwrap();
    assert!(err.1.contains("minus verify-overlap"), "{err:?}");
    let mut shallow = enabled;
    shallow[base.len() - 1] = "1";
    assert!(parse_args(&f.args("out", &shallow)).is_err());
    shallow[base.len() - 1] = "3";
    let err = parse_args(&f.args("out", &shallow)).err().unwrap();
    assert!(err.1.contains("minus verify-overlap"), "{err:?}");
}

#[test]
fn overlap_has_its_own_replay_identity() {
    let f = fixture("fd-overlap-identity");
    let digests = [
        &[][..],
        &["--verify-overlap", "1"][..],
        &["--verify-overlap", "2"][..],
        &MULTI[..],
    ]
    .map(|extra| {
        let mut cfg = parse_args(&f.args("out", extra)).unwrap();
        // The automatic output worker depends on the host's cores.
        cfg.output_worker = true;
        let text = fs::read_to_string(&cfg.manifest).unwrap();
        let mut tasks = parse_manifest(&text, &f.scratch.0, &cfg).unwrap();
        screen_journal::plan(&cfg, &mut tasks).unwrap().digest
    });
    assert_ne!(digests[0], digests[1]);
    assert_ne!(digests[0], digests[2]);
    assert_ne!(digests[1], digests[2]);
    assert!(!digests[..3].contains(&digests[3]));

    run(&f.args("out", &["--output-worker"])).unwrap();
    let before = f.ledger("out");
    let error = run(&f.args("out", &["--output-worker", "--verify-overlap", "2"])).unwrap_err();
    assert_eq!(f.ledger("out"), before, "{error:?}");
}

#[test]
fn overlapped_screen_matches_inline_results_and_stays_within_max_inflight() {
    let f = fixture("fd-overlap-parity");
    // One terminal preparation failure in the middle of the batch.
    f.manifest("tasks.json", |row| {
        let (receptor, search_box) = entry_box();
        let missing = r#""box_json":"missing.json""#.to_owned();
        (receptor, if row == 3 { missing } else { search_box })
    });
    // A missing input cannot be pinned: refuse before any journal or output.
    let err = run(&f.args("missing-overlap", &["--verify-overlap", "2"])).unwrap_err();
    assert!(
        err.1.contains("requires pinned receptor and box"),
        "{err:?}"
    );
    assert!(!f.scratch.0.join("missing-overlap").exists());
    let inline = run(&f.args("missing-inline", &[])).unwrap_err();
    assert!(inline.1.contains("1 of 7 tasks"), "{inline:?}");
    // A readable but invalid box is pinnable and remains a terminal task error.
    fs::write(f.path("missing.json"), "{}").unwrap();
    for (label, db) in [("files", false), ("db", true)] {
        let mut outs = Vec::new();
        for (name, overlap) in [("inline", None), ("overlap", Some("2"))] {
            let out = format!("{label}-{name}");
            let mut extra = vec!["--output-worker", "--profile-stages"];
            if db {
                extra.push("--result-db");
            }
            if let Some(limit) = overlap {
                extra.extend(["--verify-overlap", limit]);
            }
            let error = run(&f.args(&out, &extra)).unwrap_err();
            assert!(error.1.contains("1 of 7 tasks"), "{error:?}");
            let (intents, commits, peak) = f.ledger(&out);
            assert_eq!((intents, commits), (TASKS, TASKS));
            assert!(peak <= 4, "{peak}");
            let report = fs::read_to_string(f.path(&format!("{out}/batch_manifest.json"))).unwrap();
            let wave = if overlap.is_some() { 2 } else { 4 };
            assert!(
                report.contains(&format!(r#""max_tasks": {wave},"#)),
                "{report}"
            );
            assert_eq!(report.contains(r#""verify_overlap": 2"#), overlap.is_some());
            // Two reads and hashes per prepared task, as inline.
            let verifies = report
                .split(r#""verify_inputs""#)
                .nth(1)
                .and_then(|rest| rest.split(r#""count": "#).nth(1))
                .and_then(|rest| rest.split(',').next());
            assert_eq!(verifies, Some("14"), "{report}");
            outs.push(out);
        }
        assert_eq!(f.summary(&outs[0]), f.summary(&outs[1]));
        if !db {
            for row in (0..TASKS).filter(|row| *row != 3) {
                for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
                    let read = |out: &str| {
                        fs::read(f.path(&format!("{out}/tasks/t{row}/{name}"))).unwrap()
                    };
                    assert_eq!(read(&outs[0]), read(&outs[1]), "t{row}/{name}");
                }
            }
        }
    }
}

#[test]
fn permits_are_a_bounded_in_order_prefix_of_the_credits() {
    let f = fixture("fd-overlap-permits");
    for (out, threaded) in [("inline", false), ("threaded", true)] {
        let (mut cfg, tasks) = f.journaled(out, &["--verify-overlap", "2"]);
        cfg.output_worker = threaded;
        let stop = AtomicBool::new(false);
        let (permits, permitted) = channel();
        let (sender, replies) = channel::<Reply>();
        for index in 0..TASKS {
            sender.send((index, Ok(()))).unwrap();
        }
        drop(sender);
        // The stand-in worker replies above; its intents are synced here.
        for task in &tasks {
            screen_journal::intent(&cfg, task).unwrap();
        }
        let mut issued = Vec::new();
        let mut seen = 0;
        let outcome = drive_with_preparer(
            &cfg,
            TaskView::whole(&tasks),
            None,
            &mut WorkerGrids::default(),
            Some(Overlap::new(2, permits, &replies, &stop)),
            |index, _| {
                for permit in permitted.try_iter() {
                    assert_eq!(permit, seen);
                    seen += 1;
                }
                let committed = f.ledger(out).1;
                assert!(seen - committed <= 4, "{seen} - {committed}");
                issued.push(seen);
                prepare_one(index, &tasks[index], false, 0, &mut Default::default()).map(Some)
            },
        )
        .unwrap();
        // Two searched, two verified ahead, never a fifth open task.
        assert_eq!(issued, [1, 2, 4, 4, 6, 6, 7]);
        assert_eq!(outcome.stats.max_batch_tasks, 2);
        assert!(outcome.credits_released && outcome.drained);
        assert!(stop.load(Ordering::SeqCst));
    }
}

#[test]
fn split_never_exceeds_the_budget_and_keeps_room_for_one_output() {
    let (row, output) = (10_000, 1 << 20);
    let smallest = scratch_bytes(row).unwrap() + output + MIN_TASK_HOST_BYTES;
    for budget in [
        smallest,
        smallest + 1,
        3 * output,
        16 * output,
        1 << 36,
        u64::MAX,
    ] {
        let parts = split(budget, 32, row, output).unwrap();
        let total = parts
            .host_bytes
            .checked_add(parts.output_bytes)
            .and_then(|n| n.checked_add(parts.scratch_bytes))
            .unwrap();
        assert!(total <= budget, "{parts:?} > {budget}");
        assert!(parts.output_bytes >= output && parts.output_bytes <= 32 * output);
        assert!(parts.host_bytes >= MIN_TASK_HOST_BYTES);
    }
    assert_eq!(
        split(smallest, 32, row, output).unwrap().output_bytes,
        output
    );
    // A large budget gives every in-flight task its maximum.
    assert_eq!(
        split(1 << 36, 32, row, output).unwrap().output_bytes,
        32 * output
    );
    for (budget, row, output) in [
        (smallest - 1, row, output),
        (0, row, output),
        (u64::MAX, u64::MAX, output),
        (1 << 36, row, u64::MAX),
    ] {
        assert_eq!(split(budget, 32, row, output), None);
    }
    assert_eq!(task_output_bytes(usize::MAX, 1024), None);
}

#[test]
fn tight_host_budget_covers_tasks_outputs_and_scratch_without_stalling() {
    let f = fixture("fd-overlap-budget");
    let small = ["--verify-overlap", "2", "--host-budget-mib", "1"];
    let error = run(&f.args("refused", &small)).unwrap_err();
    assert!(error.1.contains("verification scratch"), "{error:?}");
    assert!(!f.scratch.0.join("refused").exists());

    let extra = ["--verify-overlap", "2", "--profile-stages"];
    for (out, threaded) in [("one", false), ("one-threaded", true)] {
        let (mut cfg, tasks) = f.journaled(out, &extra);
        cfg.output_worker = threaded;
        let (prepared, _) = prepare_one(0, &tasks[0], false, 0, &mut Default::default()).unwrap();
        let work = prepared.unwrap().3.work;
        // Admission charges the aligned payload and its staging together.
        let task_bytes = work.host_bytes.next_multiple_of(64) + work.staging_bytes;
        let row = tasks
            .iter()
            .map(|task| task.packed.as_ref().unwrap().byte_len().unwrap())
            .max()
            .unwrap();
        let scratch = scratch_bytes(row).unwrap();
        let output = task_output_bytes(3, 1024).unwrap();
        // Room for exactly one admitted task, one maximum output and the worker.
        cfg.host_budget_bytes = scratch + output + task_bytes;
        assert_eq!(
            partition(&cfg, tasks.iter()).unwrap(),
            Partition {
                host_bytes: task_bytes,
                output_bytes: output,
                scratch_bytes: scratch,
            }
        );
        let outcome = drive(&cfg, &tasks, None).unwrap();
        for record in &outcome.records {
            assert_eq!(
                record.status, "completed",
                "{}: {}",
                record.id, record.message
            );
        }
        assert_eq!(outcome.stats.max_batch_tasks, 1);
        assert!(outcome.stats.managed_host_charge_peak_bytes <= task_bytes);
        assert!(outcome.credits_released && outcome.drained);
        assert!(f.ledger(out).2 <= 4);
    }
}

#[test]
fn task_above_its_host_share_fails_terminally_instead_of_stalling() {
    let f = fixture("fd-overlap-oversized-task");
    for (out, threaded) in [("inline", false), ("threaded", true)] {
        let (mut cfg, tasks) = f.journaled(out, &["--verify-overlap", "2"]);
        cfg.output_worker = threaded;
        let row = tasks[0].packed.as_ref().unwrap().byte_len().unwrap();
        cfg.host_budget_bytes =
            scratch_bytes(row).unwrap() + task_output_bytes(3, 1024).unwrap() + MIN_TASK_HOST_BYTES;
        let outcome = drive(&cfg, &tasks, None).unwrap();
        for record in &outcome.records {
            assert_eq!(
                (record.status, record.failure_kind),
                ("failed", "admission")
            );
        }
        assert!(outcome.credits_released && outcome.drained);
        assert_eq!((f.ledger(out).0, f.ledger(out).1), (TASKS, TASKS));
    }
}

#[test]
fn oversized_library_row_is_refused_before_any_output() {
    let f = fixture("fd-overlap-oversized-row");
    let path = f.path("library/prepared-library.manifest");
    let original = fs::read_to_string(&path).unwrap();
    for (field, cap) in [
        (3, fd_chem::ensemble::MAX_MEMBER_MANIFEST_BYTES),
        (4, fd_chem::ensemble::MAX_MEMBER_PDBQT_BYTES),
    ] {
        let edited: String = original
            .lines()
            .map(|line| {
                let mut fields: Vec<_> = line.split(' ').map(str::to_owned).collect();
                if line.starts_with("row 0 ") {
                    fields[field] = (cap + 1).to_string();
                }
                fields.join(" ") + "\n"
            })
            .collect();
        fs::write(&path, edited).unwrap();
        let error = run(&f.args("out", &["--verify-overlap", "2"])).unwrap_err();
        assert!(error.1.contains("row 0: invalid"), "{error:?}");
        assert!(!f.scratch.0.join("out").exists());
    }
}

#[test]
fn pinned_verification_rehashes_every_file_without_parsing_the_manifest() {
    let f = fixture("fd-overlap-pinned");
    f.manifest("tasks.json", |_| {
        let (receptor, _) = entry_box();
        (receptor, r#""box_json":"box.json""#.to_owned())
    });
    fs::write(
        f.path("box.json"),
        r#"{"center":[0,0,0],"size":[24,24,24]}"#,
    )
    .unwrap();
    let (_, tasks) = f.journaled("out", &["--verify-overlap", "2"]);
    let task = &tasks[0];
    assert_eq!(
        task.receptor_companion.as_deref(),
        Some("mini_receptor.pdbqt")
    );
    let verify = |task: &TaskDef| screen_journal::verify_pinned_inputs(task, &Default::default());
    verify(task).unwrap();

    for name in ["mini_receptor.fdmol", "mini_receptor.pdbqt", "box.json"] {
        let path = f.path(name);
        let original = fs::read(&path).unwrap();
        // Same length, so only the digest can tell.
        let mut changed = original.clone();
        *changed.last_mut().unwrap() ^= 1;
        for bytes in [Some(changed), None] {
            match bytes {
                Some(bytes) => fs::write(&path, bytes).unwrap(),
                None => fs::remove_file(&path).unwrap(),
            }
            assert!(verify(task).is_err(), "{name}");
        }
        fs::write(&path, original).unwrap();
    }

    // The name comes from the trusted value, not from parsing the manifest.
    fs::rename(f.path("mini_receptor.pdbqt"), f.path("renamed.pdbqt")).unwrap();
    let mut renamed = task.clone();
    renamed.receptor_companion = Some("renamed.pdbqt".into());
    verify(&renamed).unwrap();

    let mut unpinned = task.clone();
    unpinned.receptor_companion = None;
    let error = verify(&unpinned).unwrap_err();
    assert!(error.1.contains("no pinned inputs"), "{error:?}");
}

#[test]
fn stopped_or_failed_worker_writes_no_later_intent() {
    let f = fixture("fd-overlap-worker");
    let work = |out: &str, stopped: bool, spoil: Option<usize>| {
        let (cfg, mut tasks) = f.journaled(out, &["--verify-overlap", "2"]);
        if let Some(index) = spoil {
            tasks[index].input_identity = Some(fd_optim::cache::sha256(b"another input"));
        }
        let stop = AtomicBool::new(stopped);
        let (permits, permitted) = channel();
        let (sender, replies) = channel();
        for index in 0..5 {
            permits.send(index).unwrap();
        }
        drop(permits);
        verify_permitted(&cfg, TaskView::whole(&tasks), permitted, sender, &stop);
        let replies: Vec<_> = replies.iter().map(|(i, r)| (i, r.is_ok())).collect();
        (replies, f.ledger(out).0, stop.load(Ordering::SeqCst))
    };
    assert_eq!(work("stopped", true, None), (vec![], 0, true));
    assert_eq!(
        work("spoiled", false, Some(2)),
        (vec![(0, true), (1, true), (2, false)], 3, true)
    );
}

#[test]
fn halt_waits_for_the_worker_and_returns_its_unread_error() {
    let f = fixture("fd-overlap-halt");
    let (cfg, mut tasks) = f.journaled("out", &["--verify-overlap", "2"]);
    tasks[0].input_identity = Some(fd_optim::cache::sha256(b"another input"));
    let stop = AtomicBool::new(false);
    let (permits, permitted) = channel();
    let (sender, replies) = channel();
    std::thread::scope(|scope| {
        let (cfg, tasks, stop_ref) = (&cfg, TaskView::whole(&tasks), &stop);
        scope.spawn(move || verify_permitted(cfg, tasks, permitted, sender, stop_ref));
        let mut overlap = Overlap::new(2, permits, &replies, &stop);
        overlap.permit();
        overlap.permit();
        // `halt` may set `stop` before the worker takes its first permit.
        while !stop.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let error = overlap.halt().unwrap_err();
        assert!(error.1.contains("input changed"), "{error:?}");
        overlap.permit();
        assert!(overlap.halt().is_ok());
    });
    assert_eq!(f.ledger("out").0, 1);
}

#[test]
fn verification_and_intent_faults_propagate_after_the_committed_prefix() {
    let f = fixture("fd-overlap-faults");
    for (out, threaded) in [("verify", false), ("verify-threaded", true)] {
        let (mut cfg, mut tasks) = f.journaled(out, &["--verify-overlap", "2"]);
        cfg.output_worker = threaded;
        tasks[2].input_identity = Some(fd_optim::cache::sha256(b"another input"));
        let error = drive(&cfg, &tasks, None).err().unwrap();
        assert!(error.1.contains("task t2 input changed"), "{error:?}");
        let (intents, commits, _) = f.ledger(out);
        assert_eq!((intents, commits), (3, 2));
    }

    // A task directory no intent explains makes the worker's intent fail.
    let (cfg, tasks) = f.journaled("intent", &["--verify-overlap", "2"]);
    fs::create_dir_all(f.path("intent/tasks/t2")).unwrap();
    let error = drive(&cfg, &tasks, None).err().unwrap();
    assert!(error.1.contains("no matching journal intent"), "{error:?}");
    let (intents, commits, _) = f.ledger("intent");
    assert_eq!((intents, commits), (2, 2));

    // A journal that failed a sync accepts nothing further.
    let (cfg, tasks) = f.journaled("poisoned", &["--verify-overlap", "2"]);
    cfg.journal.as_ref().unwrap().lock().unwrap().poison();
    let error = drive(&cfg, &tasks, None).err().unwrap();
    assert!(
        error.1.contains("failed before acknowledgement"),
        "{error:?}"
    );
    assert_eq!(f.ledger("poisoned"), (0, 0, 0));
}

#[test]
fn owner_fault_stops_the_worker() {
    let f = fixture("fd-overlap-owner-fault");
    let (cfg, tasks) = f.journaled("out", &["--verify-overlap", "2"]);
    let stop = AtomicBool::new(false);
    let (permits, permitted) = channel();
    let (sender, replies) = channel::<Reply>();
    for index in 0..TASKS {
        sender.send((index, Ok(()))).unwrap();
    }
    let error = drive_with_preparer(
        &cfg,
        TaskView::whole(&tasks),
        None,
        &mut WorkerGrids::default(),
        Some(Overlap::new(2, permits, &replies, &stop)),
        |_, _| Err(exec_err("owner preparation fault")),
    )
    .err()
    .unwrap();
    assert!(error.1.contains("owner preparation fault"), "{error:?}");
    assert!(stop.load(Ordering::SeqCst));
    // The permit sender is gone, so a live worker would leave its loop.
    assert_eq!(permitted.iter().collect::<Vec<_>>(), [0]);
}

#[test]
fn cancellation_halts_the_worker_before_committing() {
    let f = fixture("fd-overlap-cancel");
    for spoiled in [false, true] {
        let out = if spoiled { "spoiled" } else { "clean" };
        let (cfg, mut tasks) = f.journaled(out, &["--verify-overlap", "2"]);
        if spoiled {
            tasks[0].input_identity = Some(fd_optim::cache::sha256(b"another input"));
        }
        let stop = AtomicBool::new(false);
        let (permits, permitted) = channel();
        let (sender, replies) = channel();
        let result = std::thread::scope(|scope| {
            let (cfg, view, stop_ref) = (&cfg, TaskView::whole(&tasks), &stop);
            scope.spawn(move || verify_permitted(cfg, view, permitted, sender, stop_ref));
            // Every credit held ahead leaves no search wave: a forced stall,
            // which the argument parser refuses to configure.
            drive_with_preparer(
                cfg,
                view,
                None,
                &mut WorkerGrids::default(),
                Some(Overlap::new(4, permits, &replies, &stop)),
                |_, _| Err(exec_err("nothing is ever admitted")),
            )
        });
        if spoiled {
            // Stopping may win the race with the first intent; either the
            // verification error propagates or nothing was verified at all.
            match result {
                Err(error) => {
                    assert!(error.1.contains("input changed"), "{error:?}");
                    assert_eq!(f.ledger(out).1, 0);
                }
                Ok(_) => assert_eq!(f.ledger(out).0, TASKS),
            }
        } else {
            let outcome = result.unwrap();
            assert!(outcome.records.iter().all(|r| r.status == "cancelled"));
            let (intents, commits, _) = f.ledger(out);
            assert_eq!((intents, commits), (TASKS, TASKS));
        }
    }
}

#[test]
fn interrupted_overlapped_screen_recovers_to_the_inline_results() {
    let f = fixture("fd-overlap-recovery");
    let extra = ["--verify-overlap", "2", "--output-worker"];
    journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
    let error = run(&f.args("out", &extra)).unwrap_err();
    assert!(error.1.contains("after_commit"), "{error:?}");
    let (intents, commits, _) = f.ledger("out");
    assert_eq!(commits, 1);
    assert!(intents <= 4, "{intents}");
    run(&f.args("out", &extra)).unwrap();
    run(&f.args("inline", &["--output-worker"])).unwrap();
    for row in 0..TASKS {
        for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
            let read = |out: &str| fs::read(f.path(&format!("{out}/tasks/t{row}/{name}"))).unwrap();
            assert_eq!(read("out"), read("inline"), "t{row}/{name}");
        }
    }
}

#[test]
fn unread_worker_error_and_panic_join_the_first_failure() {
    let fail = |code, message: &str| Err::<(), _>((code, message.to_owned()));
    // The worker queues an `unread` error, then optionally panics. The owner
    // never receives it.
    let supervised = |unread: Option<&'static str>, panics: bool, owner| {
        supervise(
            2,
            move |_, replies, _: &AtomicBool| {
                if let Some(message) = unread {
                    replies.send((2, Err((3, message.to_owned())))).unwrap();
                }
                assert!(!panics, "injected worker panic");
            },
            |_| owner,
        )
    };
    let owner = || fail(7, "writer");
    assert_eq!(supervised(None, false, Ok(())), Ok(()));
    assert_eq!(supervised(None, false, owner()), owner());
    assert_eq!(
        supervised(Some("input changed"), false, Ok(())),
        fail(3, "input changed")
    );
    assert_eq!(
        supervised(Some("input changed"), false, owner()),
        fail(7, "writer; verification also failed: input changed")
    );
    assert_eq!(
        supervised(None, true, Ok(())),
        fail(1, "verification worker panicked")
    );
    assert_eq!(
        supervised(None, true, owner()),
        fail(7, "writer; verification also failed: worker panicked")
    );
    assert_eq!(
        supervised(Some("input changed"), true, owner()),
        fail(
            7,
            "writer; verification also failed: input changed; \
             verification also failed: worker panicked"
        )
    );
    // A cause the owner already reports is not repeated.
    assert_eq!(
        supervised(Some("writer"), false, owner()),
        fail(7, "writer")
    );
}

#[test]
fn panic_in_a_verification_becomes_its_reply() {
    assert_eq!(contain_panic(|| Ok(())), Ok(()));
    assert_eq!(
        contain_panic(|| panic!("injected verification panic")),
        Err((1, "verification worker panicked".to_owned()))
    );
}

#[test]
fn owner_fault_keeps_writer_and_commit_diagnostics() {
    let f = fixture("fd-overlap-both");
    // One searched task takes the single commit path, two the grouped one.
    for (grouped, commit_fails) in [(false, false), (false, true), (true, false), (true, true)] {
        let out = format!("{grouped}-{commit_fails}");
        let (cfg, tasks) = f.journaled(&out, &["--verify-overlap", "2", "--result-db"]);
        for task in &tasks[..2] {
            screen_journal::intent(&cfg, task).unwrap();
        }
        let stop = AtomicBool::new(false);
        let (permits, _permitted) = channel();
        let (sender, replies) = channel::<Reply>();
        for index in 0..3 {
            sender.send((index, Ok(()))).unwrap();
        }
        // No writer thread: every reply is queued before the owner drains.
        let (jobs, queued) = sync_channel::<WriteJob>(4);
        let (acks, written) = channel::<WorkerReply>();
        let mut queue = OutputQueue::new(Some((jobs, written)));
        let error = drive_loop(
            &cfg,
            TaskView::whole(&tasks),
            None,
            &mut WorkerGrids::default(),
            |index, _| {
                if index < 2 {
                    return prepare_one(index, &tasks[index], false, 0, &mut Default::default())
                        .map(Some);
                }
                for _ in 0..1 + usize::from(grouped) {
                    acks.send(finish_job(queued.try_recv().unwrap())).unwrap();
                }
                acks.send(Err((1, "injected writer failure".to_owned())))
                    .unwrap();
                if commit_fails {
                    journal::FAIL_AT.with(|point| point.set(Some("before_seal")));
                }
                Err((7, "injected prepare failure".to_owned()))
            },
            &mut queue,
            Some(Overlap::new(2, permits, &replies, &stop)),
        )
        .err()
        .unwrap();
        let mut expected =
            "injected prepare failure; output writer also failed: injected writer failure"
                .to_owned();
        if commit_fails {
            expected.push_str("; journal commit also failed: interrupted at before_seal");
        }
        assert_eq!(error, (7, expected), "{out}");
        assert!(stop.load(Ordering::SeqCst));
        // The failed write is never acknowledged; only the prefix commits.
        assert_eq!(queue.len(), usize::from(!grouped));
        let prefix = if commit_fails {
            0
        } else {
            1 + usize::from(grouped)
        };
        assert_eq!(f.ledger(&out).1, prefix, "{out}");
    }
}

#[test]
fn poisoned_journal_keeps_the_worker_intent_sync_error() {
    let f = fixture("fd-overlap-poisoned-cause");
    let (cfg, tasks) = f.journaled("out", &["--verify-overlap", "2"]);
    for task in &tasks[..2] {
        screen_journal::intent(&cfg, task).unwrap();
    }
    let error = supervise(
        2,
        |_, replies, _: &AtomicBool| {
            for index in 0..2 {
                replies.send((index, Ok(()))).unwrap();
            }
            // The worker fails ahead of the owner, which never receives this.
            journal::FAIL_AT.with(|point| point.set(Some("before_intent_sync")));
            let failed = screen_journal::intent(&cfg, &tasks[2]).unwrap_err();
            replies.send((2, Err(failed))).unwrap();
        },
        |overlap| {
            drive_with_preparer(
                &cfg,
                TaskView::whole(&tasks),
                None,
                &mut WorkerGrids::default(),
                Some(overlap),
                |index, _| {
                    // Break the journal before the owner observes the wave.
                    // Repeating a synced intent is a no-op until then.
                    while index == 1 && screen_journal::intent(&cfg, &tasks[0]).is_ok() {
                        std::thread::yield_now();
                    }
                    prepare_one(index, &tasks[index], false, 0, &mut Default::default()).map(Some)
                },
            )
        },
    )
    .err()
    .unwrap();
    assert_eq!(
        error,
        (
            1,
            "screen journal failed before acknowledgement: interrupted at before_intent_sync"
                .to_owned()
        )
    );
    assert_eq!(f.ledger("out").1, 0);
}

/// Journal frames of one kind for each task, in manifest order.
fn frames(f: &Fixture, out: &str, kind: &str) -> Vec<usize> {
    let text = fs::read_to_string(f.path(&format!("{out}/journal.jsonl"))).unwrap();
    let kind = format!(r#""kind":"{kind}""#);
    (0..TASKS)
        .map(|row| {
            let id = format!(r#""task_id":"t{row}""#);
            text.lines()
                .filter(|line| line.contains(&kind) && line.contains(&id))
                .count()
        })
        .collect()
}

/// Compare the stored science, including effort, poses and artifact digests,
/// independently of completion order and per-task timing.
fn database(f: &Fixture, out: &str) -> Vec<Vec<String>> {
    use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use arrow_array::{Array, Float64Array, StringArray, UInt64Array};
    let file = fs::File::open(f.path(&format!("{out}/results.parquet"))).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let mut rows = Vec::new();
    for batch in reader.build().unwrap() {
        let batch = batch.unwrap();
        for row in 0..batch.num_rows() {
            let schema = batch.schema();
            let cells = schema
                .fields()
                .iter()
                .zip(batch.columns())
                .map(|(field, column)| {
                    let any = column.as_any();
                    if field.name() == "manifest_json" {
                        assert!(!column.is_null(row));
                        let raw = any.downcast_ref::<StringArray>().unwrap().value(row);
                        let manifest =
                            journal::Object::from_json(super::super::parse_json(raw).unwrap())
                                .unwrap();
                        format!(
                            "{:?}",
                            ["effort", "poses", "artifacts"].map(|key| manifest.get(key).unwrap())
                        )
                    } else if column.is_null(row) {
                        "NULL".to_owned()
                    } else if let Some(text) = any.downcast_ref::<StringArray>() {
                        text.value(row).to_owned()
                    } else if let Some(count) = any.downcast_ref::<UInt64Array>() {
                        count.value(row).to_string()
                    } else if let Some(score) = any.downcast_ref::<Float64Array>() {
                        score.value(row).to_bits().to_string()
                    } else {
                        panic!("unexpected column {}", field.name())
                    }
                });
            rows.push(cells.collect::<Vec<_>>());
        }
    }
    rows.sort();
    rows
}

/// The batch summary without timings or cache warmth, which a restart loses.
fn science(f: &Fixture, out: &str) -> Vec<Vec<String>> {
    let mut rows = f.summary(out);
    let cache = rows[0].iter().position(|s| s == "grid_cache").unwrap();
    for row in &mut rows {
        row.remove(cache);
    }
    rows
}

/// The first unsigned value of `"key": N` in a batch manifest.
fn counter(report: &str, key: &str) -> u64 {
    let (_, rest) = report
        .split_once(&format!(r#""{key}": "#))
        .unwrap_or_else(|| panic!("no {key} in {report}"));
    let digits = rest.find(|c: char| !c.is_ascii_digit()).unwrap();
    rest[..digits].parse().unwrap()
}

fn check_resumed_attempts(f: &Fixture, prefix: &str, prior: &[usize], committed: &[usize]) {
    // In this single-owner ordered fixture, a retry replaces an interrupted
    // attempt for the same task. Count distinct open tasks across the restart.
    let mut open = [false; TASKS];
    let mut attempts = [0; TASKS];
    let mut observed = [false; TASKS];
    let journal = fs::read_to_string(f.path("resumed/journal.jsonl")).unwrap();
    for line in journal.lines() {
        let frame = journal::Object::from_json(super::super::parse_json(line).unwrap()).unwrap();
        let event = journal::Object::from_json(frame.get("event").unwrap().clone()).unwrap();
        let kind = event.string("kind").unwrap();
        if !matches!(kind, "intent" | "db_commit" | "observed") {
            continue;
        }
        let row = event.usize("ordinal").unwrap();
        assert_eq!(event.string("task_id").unwrap(), format!("t{row}"));
        if kind == "intent" {
            assert!(attempts[row] == 0 || open[row], "reopened committed t{row}");
            attempts[row] += 1;
            open[row] = true;
            observed[row] = false;
        } else {
            assert!(open[row], "{kind} without open t{row}");
            if kind == "db_commit" {
                assert!(
                    observed[row],
                    "commit without observing this attempt of t{row}"
                );
                open[row] = false;
            } else {
                assert!(!observed[row], "duplicate observation of t{row}");
                observed[row] = true;
            }
        }
        assert_eq!(event.usize("attempt").unwrap(), attempts[row]);
        assert!(open.iter().filter(|&&v| v).count() <= 4);
    }
    assert_eq!(open, [false; TASKS]);
    let (intents, commits, peak) = f.ledger_since("resumed", prefix);
    assert_eq!(commits + committed.iter().sum::<usize>(), TASKS);
    assert_eq!(intents, commits);
    assert!(peak <= 4, "restart peak: {peak}");
    for (row, count) in attempts.into_iter().enumerate() {
        assert!(committed[row] <= prior[row] && prior[row] <= 1);
        assert_eq!(
            count,
            prior[row] + usize::from(committed[row] == 0),
            "t{row}"
        );
    }
}

/// The readers the live test relies on, checked without a GPU.
#[test]
fn overlap_database_and_ledger_readers_match_a_resumed_cpu_run() {
    let f = fixture("fd-overlap-db-replay");
    let extra = ["--verify-overlap", "2", "--result-db", "--profile-stages"];
    run(&f.args("full", &extra)).unwrap();
    let expected = database(&f, "full");
    assert_eq!(expected.len(), TASKS);
    journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
    let error = run(&f.args("resumed", &extra)).unwrap_err();
    assert!(error.1.contains("after_commit"), "{error:?}");
    let committed = frames(&f, "resumed", "db_commit");
    let done = committed.iter().sum::<usize>();
    assert!(done > 0 && done < TASKS, "{committed:?}");
    let prefix = fs::read_to_string(f.path("resumed/journal.jsonl")).unwrap();
    let prior = frames(&f, "resumed", "intent");
    assert!(f.ledger("resumed").2 <= 4);
    run(&f.args("resumed", &extra)).unwrap();
    check_resumed_attempts(&f, &prefix, &prior, &committed);
    assert_eq!(frames(&f, "resumed", "db_commit"), [1; TASKS]);
    assert_eq!(frames(&f, "full", "intent"), [1; TASKS]);
    assert_eq!(frames(&f, "full", "observed"), [1; TASKS]);
    assert_eq!(database(&f, "resumed"), expected);
    assert_eq!(science(&f, "resumed"), science(&f, "full"));
    let report = fs::read_to_string(f.path("full/batch_manifest.json")).unwrap();
    assert_eq!(counter(&report, "completed"), TASKS as u64);
    let (_, profile) = report.split_once(r#""db_observe_group""#).unwrap();
    assert!(counter(profile, "count") > 0, "{report}");

    // Replaying a finished run adds no work to the ledger.
    let ledger = || ["intent", "observed", "db_commit"].map(|k| frames(&f, "full", k));
    let finished = ledger();
    run(&f.args("full", &extra)).unwrap();
    assert_eq!(ledger(), finished);
    assert_eq!(database(&f, "full"), expected);
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_overlap_early_refill_matches_baseline_and_replays() {
    let f = fixture("fd-overlap-live-refill");
    let args = |out: &str, refill: bool| {
        let mut args = f.args(
            out,
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--optimizer",
                "opt00",
                "--ordered-pair-gradients",
                "--reuse-workspaces",
                "--result-db",
                "--verify-overlap",
                "2",
                "--output-worker",
                "--profile-stages",
            ],
        );
        if refill {
            args.push("--refill-before-observe".into());
        }
        // Give the host a chance to overlap preparations. The GPU may still
        // settle a whole wave in one poll; the window itself is tested above.
        let steps = args.iter().position(|a| a == "--mc-steps").unwrap() + 1;
        args[steps] = "2000".into();
        args
    };
    // Checks one complete run and returns its batch manifest.
    let check = |out: &str| {
        assert_eq!(f.ledger(out).1, TASKS, "{out}");
        assert_eq!(frames(&f, out, "db_commit"), [1; TASKS], "{out}");
        let report = fs::read_to_string(f.path(&format!("{out}/batch_manifest.json"))).unwrap();
        assert!(report.contains(r#""backend": "cuda""#), "{report}");
        assert!(
            report.contains(r#""credits_released": true"#)
                && report.contains(r#""pipeline_drained": true"#),
            "{report}"
        );
        report
    };

    for (out, refill) in [("baseline", false), ("refill", true)] {
        run(&args(out, refill)).unwrap();
        let report = check(out);
        let (intents, _, peak) = f.ledger(out);
        assert_eq!(intents, TASKS, "{out}");
        assert!(peak <= 4, "{out}: {peak}");
        assert_eq!(frames(&f, out, "intent"), [1; TASKS], "{out}");
        assert_eq!(frames(&f, out, "observed"), [1; TASKS], "{out}");
        assert_eq!(counter(&report, "completed"), TASKS as u64);
        assert_eq!(counter(&report, "packed_tasks"), TASKS as u64);
        assert!(counter(&report, "workspace_reuses") > 0, "{report}");
        assert_eq!(
            report.contains(r#""refill_before_observe": true"#),
            refill,
            "{report}"
        );
        // A poll can settle both slots with one observation already waiting
        // under refill. Singletons are legal when the other slot is idle.
        let (_, profile) = report.split_once(r#""db_observe_group""#).unwrap();
        let observes = counter(profile, "count");
        let max_group = if refill { 3 } else { 2 };
        assert!(
            (TASKS.div_ceil(max_group) as u64..=TASKS as u64).contains(&observes),
            "{out}: {observes} observes"
        );
        let peak_bytes = counter(&report, "managed_host_charge_peak_bytes");
        assert!(peak_bytes > 0);
        eprintln!("{out}: {observes} observe groups, peak host charge {peak_bytes} bytes");
    }
    let expected = database(&f, "baseline");
    assert_eq!(expected.len(), TASKS);
    assert_eq!(expected, database(&f, "refill"));
    assert_eq!(science(&f, "baseline"), science(&f, "refill"));

    // Replaying a finished run adds no work to the ledger.
    let ledger = |out: &str| ["intent", "observed", "db_commit"].map(|k| frames(&f, out, k));
    let finished = ledger("refill");
    run(&args("refill", true)).unwrap();
    assert_eq!(ledger("refill"), finished);
    assert_eq!(database(&f, "refill"), expected);

    // Interrupt after the first durable commit, then resume.
    let resumed = args("resumed", true);
    journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
    let error = run(&resumed).unwrap_err();
    assert!(error.1.contains("after_commit"), "{error:?}");
    let committed = frames(&f, "resumed", "db_commit");
    let done = committed.iter().sum::<usize>();
    assert!(done > 0 && done < TASKS, "{committed:?}");
    assert!(f.ledger("resumed").2 <= 4);
    let prefix = fs::read_to_string(f.path("resumed/journal.jsonl")).unwrap();
    let prior = frames(&f, "resumed", "intent");
    run(&resumed).unwrap();
    check("resumed");
    check_resumed_attempts(&f, &prefix, &prior, &committed);
    assert_eq!(database(&f, "resumed"), expected);
    assert_eq!(science(&f, "resumed"), science(&f, "baseline"));
}
