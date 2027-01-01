use super::*;
use crate::dock::checked_effort;
use crate::scratch::Scratch;

#[test]
fn exact_oom_retry_is_counted_separately_from_splits_and_task_attempts() {
    let cfg = manifest_args();
    let tasks = parse_manifest(
        &format!("[{}]", synthetic_task("a", "")),
        Path::new("."),
        &cfg,
    )
    .unwrap();
    let mut outcome = Outcome {
        records: vec![TaskRecord::failed("a", "search", "failed", Cache::Miss)],
        assigned_devices: vec![None],
        stats: Stats::default(),
        credits_released: true,
        drained: false,
    };
    let telemetry = summarize_telemetry(&outcome, 1.0);
    assert!(!format_batch_json(&cfg, &tasks, &outcome, &telemetry, 1.0)
        .contains("workspace_oom_exact_retries"));
    assert!(!format_batch_json(&cfg, &tasks, &outcome, &telemetry, 1.0)
        .contains("grid_oom_exact_retries"));
    let worker = Stats {
        grid_oom_exact_retries: 3,
        workspace_oom_exact_retries: 1,
        ..Default::default()
    };
    add_stats(&mut outcome.stats, &worker);
    add_stats(&mut outcome.stats, &worker);
    let report = format_batch_json(&cfg, &tasks, &outcome, &telemetry, 1.0);
    parse_json(&report).unwrap();
    assert!(report.contains(r#""workspace_oom_splits": 0, "workspace_oom_exact_retries": 2"#));
    assert!(report.contains(r#""grid_oom_exact_retries": 6"#));
}

#[test]
fn grid_retry_preserves_load_until_drain_and_never_retries_a_second_time() {
    use fd_cli::cuda_runtime::GridBuildError;
    use fd_cuda::CudaError;
    let failed =
        |fn_name, code| GridBuildError::Device(CudaError::DriverCallFailed { fn_name, code });
    let oom = failed("cuMemAlloc_v2", 2);
    assert!(retry_grid_build(&oom, false));
    assert!(!retry_grid_build(&oom, true));
    assert!(!retry_grid_build(&failed("cuMemAllocHost_v2", 2), false));
    assert!(!retry_grid_build(&failed("cuMemAlloc_v2", 700), false));
    assert!(!retry_grid_build(
        &GridBuildError::from((3, "cuMemAlloc_v2: 2".into())),
        false
    ));

    let mut held = Some((1, "original reservation"));
    for active in [4, 3, 1] {
        assert!(!can_dispatch_resident(active, held.is_some(), 8));
        assert!(wait_for_resident_chunk(
            true,
            false,
            true,
            held.is_some(),
            true
        ));
        assert_eq!(take_oom_retry(&mut held, active), None);
    }
    assert_eq!(take_oom_retry(&mut held, 0), Some("original reservation"));
    assert_eq!(take_oom_retry(&mut held, 0), None);
}

#[test]
fn profile_stages_is_opt_in_and_rejects_duplicates() {
    let args = ["--manifest", "unused", "--out-dir", "unused"].map(str::to_owned);
    assert!(!parse_args(&args).unwrap().profile_stages);
    let mut args = args.to_vec();
    args.push("--profile-stages".to_owned());
    assert!(parse_args(&args).unwrap().profile_stages);
    args.push("--profile-stages".to_owned());
    assert!(parse_args(&args)
        .err()
        .unwrap()
        .1
        .contains("duplicate option"));
}

#[test]
fn wave_history_tracks_terminal_failures_and_bounds_retention() {
    let mut cfg = manifest_args();
    let count = WAVE_INTERVAL * 3 + 1;
    let rows = (0..count)
        .map(|i| synthetic_task(&format!("task-{i}"), ""))
        .collect::<Vec<_>>();
    let tasks = parse_manifest(&format!("[{}]", rows.join(",")), Path::new("."), &cfg).unwrap();
    let run = |cfg: &ScreenArgs| {
        let outcome = drive_with_preparer(
            cfg,
            TaskView::whole(&tasks),
            None,
            &mut WorkerGrids::default(),
            None,
            |_, _| Ok(Some((Err((1, "preparation failed".into())), 0.0))),
        )
        .unwrap();
        let telemetry = summarize_telemetry(&outcome, 1.0);
        let json = format_batch_json(cfg, &tasks, &outcome, &telemetry, 1.0);
        (outcome.stats, json)
    };
    let (disabled, json) = run(&cfg);
    assert!(disabled.waves.recent.is_empty());
    assert!(!json.contains("scheduler_wave_history"));

    cfg.profile_stages = true;
    let (stats, json) = run(&cfg);
    assert_eq!(stats.waves.live_samples, 3);
    assert_eq!(stats.waves.recent.len(), 4);
    assert_eq!(stats.waves.recent.front().unwrap().terminal, WAVE_INTERVAL);
    assert!(stats.waves.recent.iter().map(|s| s.elapsed).is_sorted());
    let exit = stats.waves.recent.back().unwrap();
    assert!(exit.exit);
    assert_eq!(exit.terminal, count);
    assert_eq!(exit.scheduler, SchedulerUsage::default());
    assert_eq!(exit.credits, ResourceUsage::default());
    assert_eq!(stats.drain_samples, 1);
    parse_json(&json).unwrap();
    assert!(json.contains(r#""max_ready_wait_ms_so_far": null"#));
    assert!(json.contains(r#""device_ordinal": null"#));
    assert!(json.contains(r#""phase": "live""#));
    assert!(json.contains(r#""phase": "exit""#));

    let mut merged = Stats::default();
    add_stats(&mut merged, &stats);
    add_stats(&mut merged, &stats);
    assert_eq!(merged.waves.live_samples, 2 * stats.waves.live_samples);
    assert_eq!(merged.waves.recent.len(), 8);
    for i in 0..=WAVE_HISTORY_LIMIT {
        merged.waves.push(WaveSample {
            terminal: i,
            ..*exit
        });
    }
    assert_eq!(merged.waves.recent.len(), WAVE_HISTORY_LIMIT);
    assert_eq!(merged.waves.recent.front().unwrap().terminal, 1);
    assert_eq!(merged.drain_samples, 2);
}

#[test]
fn wave_history_counts_writer_acks_and_observes_live_leases_once_per_crossing() {
    let mut cfg = manifest_args();
    cfg.profile_stages = true;
    let n = 2 * WAVE_INTERVAL + 3;
    let config = PipelineConfig {
        target_batch: n,
        max_wait: 0,
        host_items: n,
        output_items: n,
        host_bytes: 65536,
        output_bytes: 65536,
        staging_bytes: 16384,
        alignment: 1,
        seed: 1,
    };
    let device = DeviceCapacity {
        ordinal: 0,
        slots: 1,
        bytes: 65536,
        grid_entries: 1,
    };
    let mut pipe = StreamingPipeline::new(config, vec![device], (0..n as u64).map(TaskId)).unwrap();
    pipe.enable_ready_wait().unwrap();
    let mut history = WaveHistory::default();
    let pool = crate::dock::ResidentPool::default();
    for i in 0..n {
        let mut spec = placeholder_spec(i);
        spec.key.grid_key = "g".into();
        pipe.admit(spec).unwrap();
        pipe.finish_preparation(TaskId(i as u64), Ok(()), 0)
            .unwrap();
    }
    let load = pipe.start_grid_load(0, "g", 16).unwrap();
    pipe.finish_grid_load(load, Ok(()), 0).unwrap();
    let ticket = pipe.dispatch(0).unwrap().unwrap();
    assert_eq!(pipe.scheduler_usage().grid_pins, 1);
    let completed = ticket
        .tasks
        .iter()
        .map(|a| (a.id, a.attempt, Ok(())))
        .collect();
    let writes = pipe
        .complete_batch(ticket.id, BatchOutcome::Finished(completed))
        .unwrap();
    history.observe(&cfg, &pipe, &pool, false);
    assert!(history.recent.is_empty());
    for a in &writes[..n - 1] {
        pipe.finish_write(a.id, a.attempt, Ok(())).unwrap();
    }
    history.observe(&cfg, &pipe, &pool, false);
    history.observe(&cfg, &pipe, &pool, false);
    assert_eq!(history.live_samples, 1);
    let sample = history.recent.front().unwrap();
    assert_eq!(sample.terminal, n - 1);
    assert_eq!(sample.scheduler.unfinished, 1);
    assert_eq!(sample.scheduler.grid_pins, 0);
    assert_eq!(sample.credits.host_items, 1);
    assert_eq!(sample.credits.output_items, 1);
    // The last task is writing; previously dispatched tasks are not queued.
    assert_eq!(sample.ready, 0);
    assert_eq!(sample.ready_wait.unwrap().0, n as u64);
}

#[test]
fn loading_grid_may_settle_its_own_representative_before_oom_retry() {
    let config = PipelineConfig {
        target_batch: 1,
        max_wait: 0,
        host_items: 3,
        host_bytes: 65536,
        output_items: 3,
        output_bytes: 65536,
        staging_bytes: 16384,
        alignment: 1,
        seed: 1,
    };
    let device = DeviceCapacity {
        ordinal: 0,
        slots: 2,
        bytes: 65536,
        grid_entries: 2,
    };
    let mut pipe = StreamingPipeline::new(config, vec![device], (0..3).map(TaskId)).unwrap();
    for (index, key, bytes) in [(0, "first", 1), (1, "second", 65535), (2, "second", 1)] {
        let mut spec = placeholder_spec(index);
        spec.key.grid_key = key.into();
        spec.work.device_bytes = bytes;
        pipe.admit(spec).unwrap();
        pipe.finish_preparation(TaskId(index as u64), Ok(()), 0)
            .unwrap();
    }
    let first = pipe.start_grid_load(0, "first", 16).unwrap();
    pipe.finish_grid_load(first, Ok(()), 0).unwrap();
    let active = pipe.dispatch(0).unwrap().unwrap();
    assert_eq!(active.tasks[0].id, TaskId(0));
    assert!(pipe.ledger().terminal(TaskId(1)).is_none());
    let load = pipe.start_grid_load(0, "second", 16).unwrap();
    assert!(matches!(
        pipe.ledger().terminal(TaskId(1)),
        Some(TerminalStatus::Failed(Failure::Capacity))
    ));
    assert!(pipe.ledger().terminal(TaskId(2)).is_none());
    let mut retry = Some((1, (1usize, load)));
    let mut live = vec![1usize, 2];
    live.retain(|&i| !retire_before_dispatch(&pipe, i, &retry));
    assert_eq!(live, [1, 2]);
    assert!(take_oom_retry(&mut retry, 1).is_none());
    let done = active
        .tasks
        .iter()
        .map(|a| (a.id, a.attempt, Ok(())))
        .collect();
    pipe.complete_batch(active.id, BatchOutcome::Finished(done))
        .unwrap();
    let (index, load) = take_oom_retry(&mut retry, 0).unwrap();
    assert!(live.contains(&index));
    pipe.finish_grid_load(load, Ok(()), 1).unwrap();
    assert_eq!(pipe.scheduler_usage().pending_loads, 0);
    assert!(retire_before_dispatch(&pipe, 1, &retry));
    let next = pipe.dispatch(1).unwrap().unwrap();
    assert_eq!(next.tasks.len(), 1);
    assert_eq!(next.tasks[0].id, TaskId(2));
}

#[test]
fn grid_retry_releases_only_the_largest_private_idle_grid() {
    let config = PipelineConfig {
        target_batch: 1,
        max_wait: 0,
        host_items: 1,
        host_bytes: 65536,
        output_items: 1,
        output_bytes: 65536,
        staging_bytes: 16384,
        alignment: 1,
        seed: 1,
    };
    let device = DeviceCapacity {
        ordinal: 0,
        slots: 1,
        bytes: 65536,
        grid_entries: 8,
    };
    let mut pipe = StreamingPipeline::new(config, vec![device], [TaskId(0)]).unwrap();
    let mut grids = BTreeMap::new();
    let mut resident = BTreeMap::new();
    for (key, bytes) in [
        ("pinned", 500_u64),
        ("requested", 400),
        ("shared", 300),
        ("large", 200),
        ("small", 100),
    ] {
        let load = pipe.start_grid_load(0, key, bytes).unwrap();
        pipe.finish_grid_load(load, Ok(()), 0).unwrap();
        grids.insert(key.to_owned(), Rc::new(()));
        resident.insert(key.to_owned(), bytes);
    }
    // A scheduler pin that the `Rc` count does not show.
    let mut spec = placeholder_spec(0);
    spec.key.grid_key = "pinned".into();
    pipe.admit(spec).unwrap();
    pipe.finish_preparation(TaskId(0), Ok(()), 0).unwrap();
    let _ticket = pipe.dispatch(0).unwrap().unwrap();
    let _shared = Rc::clone(&grids["shared"]);
    let held = pipe.start_grid_load(0, "target", 40).unwrap();
    let charged = pipe.wave_usage().2;

    let mut release = |pipe: &mut StreamingPipeline, requested: &[&str], target_bytes: u64| {
        let requested = requested.iter().copied().collect();
        release_retry_grid(
            pipe,
            0,
            &mut grids,
            &mut resident,
            &requested,
            ("target", target_bytes),
        )
    };
    // The byte ledger disagrees with the scheduler.
    assert!(!release(&mut pipe, &["requested"], 41));
    // The scheduler rejects the selected grid: do not try another one.
    assert!(!release(&mut pipe, &["requested"], 40));
    assert_eq!(pipe.wave_usage().2, charged);
    assert!(release(&mut pipe, &["pinned", "requested"], 40));
    assert_eq!(pipe.wave_usage().2, charged - 200);
    assert_eq!(pipe.scheduler_usage().pending_loads, 1);
    assert_eq!(pipe.scheduler_usage().grid_pins, 1);
    assert!(grids.keys().eq(resident.keys()));
    assert!(grids.keys().eq(["pinned", "requested", "shared", "small"]));

    // The held reservation still completes, and the released key can reload.
    pipe.finish_grid_load(held, Ok(()), 0).unwrap();
    let reload = pipe.start_grid_load(0, "large", 200).unwrap();
    pipe.finish_grid_load(reload, Ok(()), 0).unwrap();
}

#[test]
fn grid_load_reports_rejection_before_any_eviction() {
    use fd_optim::streaming::PipelineError;

    let config = PipelineConfig {
        target_batch: 1,
        max_wait: 0,
        host_items: 1,
        host_bytes: 65536,
        output_items: 1,
        output_bytes: 65536,
        staging_bytes: 16384,
        alignment: 1,
        seed: 1,
    };
    let device = DeviceCapacity {
        ordinal: 0,
        slots: 1,
        bytes: 65536,
        grid_entries: 1,
    };
    let mut pipe = StreamingPipeline::new(config, vec![device], [TaskId(0)]).unwrap();
    let mut spec = placeholder_spec(0);
    spec.key.grid_key = "g".into();
    pipe.admit(spec).unwrap();
    pipe.finish_preparation(TaskId(0), Ok(()), 0).unwrap();
    let load = pipe.start_grid_load(0, "g", 16).unwrap();
    pipe.finish_grid_load(load, Ok(()), 0).unwrap();
    let ticket = pipe.dispatch(0).unwrap().unwrap();

    let mut releases = 0;
    assert!(matches!(
        reserve_grid_load(&mut pipe, 0, "next", 16, || releases += 1),
        Err(PipelineError::Backpressure)
    ));
    assert!(matches!(
        reserve_grid_load(&mut pipe, 0, "huge", 65537, || releases += 1),
        Err(PipelineError::Oversize)
    ));
    assert_eq!(releases, 0);
    assert_eq!(pipe.scheduler_usage().grid_pins, 1);

    let completed = ticket
        .tasks
        .iter()
        .map(|a| (a.id, a.attempt, Ok(())))
        .collect();
    pipe.complete_batch(ticket.id, BatchOutcome::Finished(completed))
        .unwrap();
    let load = reserve_grid_load(&mut pipe, 0, "next", 16, || releases += 1).unwrap();
    assert_eq!(releases, 1);
    assert_eq!(load.evicted_grids(), ["g"]);
    pipe.finish_grid_load(load, Ok(()), 0).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn interrupted_screen_reuses_a_durable_commit_and_retries_an_uncommitted_task() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("fd-screen-journal-replay");
    let dir = &scratch.0;
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    let manifest = dir.join("request.json");
    let entries = ["first", "second"].map(|id| format!(
        r#"{{"task_id":"{id}","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
    ));
    fs::write(&manifest, format!("[{}]", entries.join(","))).unwrap();
    let output = dir.join("out");
    let args = [
        "--manifest",
        manifest.to_str().unwrap(),
        "--out-dir",
        output.to_str().unwrap(),
        "--resume",
        "--output-worker",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "3",
        "--local-evals",
        "32",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
        "--num-modes",
        "1",
    ]
    .map(str::to_owned);
    journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
    let failure = run(&args).unwrap_err();
    assert!(failure.1.contains("after_commit"), "{failure:?}");
    assert!(!output.join("batch_manifest.json").exists());
    let committed_poses = fs::read(output.join("tasks/first/poses.pdbqt")).unwrap();
    let prefix = fs::read(output.join("journal.jsonl")).unwrap();
    run(&args).unwrap();
    let ledger = fs::read(output.join("journal.jsonl")).unwrap();
    assert!(ledger.starts_with(&prefix));
    assert_eq!(
        fs::read(output.join("tasks/first/poses.pdbqt")).unwrap(),
        committed_poses
    );
    let summary = fs::read_to_string(output.join("batch_summary.tsv")).unwrap();
    let ids: Vec<_> = summary
        .lines()
        .skip(1)
        .map(|line| line.split('\t').next().unwrap())
        .collect();
    assert_eq!(ids, ["first", "second"]);
    let events = String::from_utf8(ledger).unwrap();
    assert_eq!(events.matches(r#""kind":"committed""#).count(), 2);
    let report = fs::read_to_string(output.join("batch_manifest.json")).unwrap();
    assert!(report.contains(r#""verified_tasks_reused": 1"#));
}

#[test]
fn lead_pending_keeps_pending_order_for_every_done_set() {
    for count in 0..=5usize {
        for done in 0..1u32 << count {
            let original: Vec<_> = (0..count).collect();
            let mut items = original.clone();
            let lead = lead_pending(&mut items, |item| Ok::<_, ()>(done & (1 << *item) == 0));
            let expected: Vec<_> = original
                .iter()
                .copied()
                .filter(|item| done & (1 << item) == 0)
                .collect();
            assert_eq!(items[..lead.unwrap()], expected, "{count} {done:b}");
            items.sort_unstable();
            assert_eq!(items, original, "{count} {done:b}");
        }
    }
}

/// Resume with arbitrary tasks already committed but no finalized batch.
#[cfg(target_os = "linux")]
#[test]
fn resume_with_interleaved_commits_matches_a_fresh_screen_in_manifest_order() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("fd-screen-journal-interleaved");
    let dir = &scratch.0;
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    // Distinct seeds and two preparation failures expose any mispairing of
    // a task with another task's record.
    let ids = ["a", "b", "c", "d", "e"];
    let entries = ids.iter().zip(3..).map(|(id, seed)| {
        let entry = seeded_3ptb_entry(&fixture, id, seed);
        if matches!(*id, "c" | "d") {
            entry.replace("ligand.fdmol", "absent.fdmol")
        } else {
            entry
        }
    });
    let manifest_text = format!("[{}]", entries.collect::<Vec<_>>().join(","));
    let manifest = dir.join("request.json");
    fs::write(&manifest, &manifest_text).unwrap();
    let args = |out: &Path| {
        [
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
            "--resume",
            "--exhaustiveness",
            "1",
            "--mc-steps",
            "2",
            "--local-evals",
            "16",
            "--spacing",
            "1",
            "--cpu-threads",
            "1",
            "--num-modes",
            "1",
        ]
        .map(str::to_owned)
    };
    // Everything but timing and grid-cache reuse, which depend on the run.
    let rows = |out: &Path| -> Vec<Vec<String>> {
        fs::read_to_string(out.join("batch_summary.tsv"))
            .unwrap()
            .lines()
            .map(|line| {
                let cells: Vec<_> = line.split('\t').map(str::to_owned).collect();
                [&cells[..6], &cells[8..]].concat()
            })
            .collect()
    };
    let task_lines = |out: &Path| -> Vec<String> {
        fs::read_to_string(out.join("batch_manifest.json"))
            .unwrap()
            .lines()
            .filter_map(|line| line.split_once("\"seed\":"))
            .map(|(_, tail)| tail.split(',').next().unwrap().trim().to_owned())
            .collect()
    };

    let fresh = dir.join("fresh");
    let failed = run(&args(&fresh)).unwrap_err();
    let expected = rows(&fresh);
    assert_eq!(expected.len(), ids.len() + 1);
    let seeds = task_lines(&fresh);
    assert_eq!(seeds.len(), ids.len());
    // Terminal evaluation totals, which a resume must reproduce exactly.
    let totals = |out: &Path| -> Vec<(String, u64)> {
        let text = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
        let Json::Object(top) = parse_json(&text).unwrap() else {
            panic!("manifest is not an object");
        };
        let Some((_, Json::Object(stage))) = top.into_iter().find(|(k, _)| k == "stage_timing_ms")
        else {
            panic!("no stage_timing_ms object");
        };
        [
            "total_evaluations",
            "direct_refine_evaluations",
            "tasks_with_unknown_evaluations",
        ]
        .map(|key| match stage.iter().find(|(k, _)| k == key) {
            Some((_, Json::Uint(n))) => (key.to_owned(), *n),
            other => panic!("{key}: {other:?}"),
        })
        .to_vec()
    };
    let fresh_totals = totals(&fresh);
    assert!(fresh_totals[0].1 > 0, "{fresh_totals:?}");
    let fresh_b = journal_attempt_spent(
        &fs::read_to_string(fresh.join("journal.jsonl")).unwrap(),
        "b",
    );
    assert!(
        matches!(fresh_b[..], [Some(spent)] if spent > 0),
        "{fresh_b:?}"
    );

    for (case, committed) in [&[][..], &[1, 3], &[0, 4], &[0, 1, 2, 3, 4]]
        .into_iter()
        .enumerate()
    {
        let out = dir.join(format!("case-{case}"));
        {
            let mut cfg = parse_args(&args(&out)).unwrap();
            let mut tasks = parse_manifest(&manifest_text, dir, &cfg).unwrap();
            let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
            let listed: Vec<_> = tasks
                .iter()
                .map(|task| (task.ordinal, task.id.as_str()))
                .collect();
            let journal = journal::Journal::open(&out, &plan, &listed).unwrap();
            let mut done = Vec::new();
            for &ordinal in committed {
                let mut def = tasks[ordinal].clone();
                def.journal_attempt = 1;
                def.dock.out_dir = journal
                    .stage_path(ordinal, 1)
                    .to_string_lossy()
                    .into_owned();
                done.push(def);
            }
            cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));
            if !done.is_empty() {
                let outcome = drive(&cfg, &done, None).unwrap();
                for (def, record) in done.iter().zip(outcome.records) {
                    screen_journal::commit(&cfg, def, record, None).unwrap();
                }
            }
            // An interrupted attempt of a pending task is retried.
            if case == 1 {
                let mut def = tasks[2].clone();
                def.journal_attempt = 1;
                screen_journal::intent(&cfg, &def).unwrap();
            }
            // An interrupted attempt that observed search work but never
            // sealed refinement: its effort is recorded yet unknown in sum.
            if case == 2 {
                let mut def = tasks[1].clone();
                def.journal_attempt = 1;
                screen_journal::intent(&cfg, &def).unwrap();
                screen_journal::observe(&cfg, std::iter::once((&def, 7))).unwrap();
            }
        }
        assert!(!out.join("batch_manifest.json").exists());

        assert_eq!(run(&args(&out)).unwrap_err(), failed, "case {case}");
        assert_eq!(rows(&out), expected, "case {case}");
        assert_eq!(task_lines(&out), seeds, "case {case}");
        for id in ["a", "b", "e"] {
            let poses = Path::new("tasks").join(id).join("poses.pdbqt");
            assert_eq!(
                fs::read(out.join(&poses)).unwrap(),
                fs::read(fresh.join(&poses)).unwrap(),
                "case {case}: {id}"
            );
        }
        let report = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
        assert!(report.contains(&format!(r#""verified_tasks_reused": {}"#, committed.len())));
        let events = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        assert_eq!(events.matches(r#""kind":"committed""#).count(), ids.len());
        assert_eq!(
            journal_attempt_spent(&events, "c").len(),
            if case == 1 { 2 } else { 1 }
        );
        // The prior observation stays in the ledger, apart from the
        // terminal totals, which equal a fresh screen's.
        let prior = r#""search_evaluations":7,"search_complete":true,"refinement_evaluations":0,"refinement_complete":false"#;
        assert_eq!(events.matches(prior).count(), usize::from(case == 2));
        let expected_b: Vec<_> = if case == 2 { vec![None] } else { vec![] }
            .into_iter()
            .chain(fresh_b.iter().copied())
            .collect();
        assert_eq!(
            journal_attempt_spent(&events, "b"),
            expected_b,
            "case {case}"
        );
        assert_eq!(totals(&out), fresh_totals, "case {case}");
    }

    // A shard that owns no task still finalizes an empty batch.
    fs::write(
        &manifest,
        format!("[{}]", seeded_3ptb_entry(&fixture, "a", 3)),
    )
    .unwrap();
    let empty = dir.join("empty");
    let mut shard = args(&empty).to_vec();
    shard.extend(["--shard-index", "1", "--shard-count", "2"].map(str::to_owned));
    run(&shard).unwrap();
    assert_eq!(rows(&empty).len(), 1);
    assert!(task_lines(&empty).is_empty());
}

/// Cells of every canonical row by table, ignoring the columns derived
/// from the run id, and the attempt history and work that legitimately
/// differ for a task whose earlier attempt was interrupted, so two runs of
/// one request compare equal.
#[cfg(target_os = "linux")]
fn canonical_projection(dataset: &Path) -> Vec<(&'static str, Vec<String>)> {
    use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use arrow_array::Array;
    let mut rows = Vec::new();
    for table in ["molecules", "conformers", "tasks", "poses"] {
        let file = fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
        for batch in ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
        {
            let batch = batch.unwrap();
            for row in 0..batch.num_rows() {
                let cells: Vec<_> = batch
                    .schema()
                    .fields()
                    .iter()
                    .zip(batch.columns())
                    .filter(|(field, _)| {
                        !matches!(
                            field.name().as_str(),
                            "run_id"
                                | "pose_id"
                                | "parent_pose_id"
                                | "evaluations"
                                | "work_evaluations"
                                | "attempts"
                                | "attempt_id"
                        )
                    })
                    .map(|(field, column)| format!("{}={:?}", field.name(), column.slice(row, 1)))
                    .collect();
                rows.push((table, cells));
            }
        }
    }
    rows
}

/// Effort of each attempt of `id` as the journal recorded it: known only
/// when both the search and refinement counters were complete.
#[cfg(target_os = "linux")]
fn journal_attempt_spent(ledger: &str, id: &str) -> Vec<Option<u64>> {
    fn number(line: &str, key: &str) -> u64 {
        let at = line.find(key).unwrap() + key.len();
        line[at..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }
    let mut attempts: Vec<Option<u64>> = Vec::new();
    for line in ledger
        .lines()
        .filter(|l| l.contains(&format!(r#""task_id":"{id}""#)) && l.contains(r#""kind":""#))
    {
        let attempt = number(line, r#""attempt":"#) as usize;
        if line.contains(r#""kind":"intent""#) {
            attempts.push(None);
        } else if line.contains(r#""work":{"#) {
            let done = line.contains(r#""search_complete":true"#)
                && line.contains(r#""refinement_complete":true"#);
            attempts[attempt - 1] = done.then(|| {
                number(line, r#""search_evaluations":"#)
                    + number(line, r#""refinement_evaluations":"#)
            });
        }
    }
    attempts
}

#[cfg(target_os = "linux")]
fn seeded_3ptb_entry(fixture: &str, id: &str, seed: u32) -> String {
    format!(
        r#"{{"task_id":"{id}","seed":{seed},"receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
    )
}

#[cfg(target_os = "linux")]
fn canonical_resume_args(dir: &Path, name: &str) -> Vec<String> {
    let manifest = dir.join("request.json");
    if !manifest.exists() {
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let tiny = format!(
            r#"{{"task_id":"tiny","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box":{{"center":[-1.8555,14.366,16.748],"size":[0.5,0.5,0.5]}}}}"#
        );
        let missing = format!(
            r#"{{"task_id":"missing","receptor":"{fixture}/absent.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
        );
        fs::write(
            &manifest,
            format!(
                "[{},{tiny},{missing},{}]",
                seeded_3ptb_entry(&fixture, "good-1", 3),
                seeded_3ptb_entry(&fixture, "good-2", 9)
            ),
        )
        .unwrap();
    }
    canonical_cli_args(
        &manifest,
        &dir.join(format!("{name}-out")),
        &dir.join(format!("{name}-ds")),
    )
}

#[cfg(target_os = "linux")]
fn canonical_cli_args(manifest: &Path, out: &Path, dataset: &Path) -> Vec<String> {
    [
        "--manifest",
        manifest.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--parquet-dir",
        dataset.to_str().unwrap(),
        "--result-schema",
        "v1",
        "--refine-direct",
        "rescore",
        "--resume",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--num-modes",
        "2",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
    ]
    .map(str::to_owned)
    .to_vec()
}

/// Entry of the interrupted process: runs the screen until the journal
/// boundary named by the environment exits it.
#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_child() {
    if let Some(args) = std::env::var_os("FD_TEST_SCREEN_ARGS") {
        let args: Vec<String> = args
            .to_str()
            .unwrap()
            .split('\n')
            .map(str::to_owned)
            .collect();
        let _ = run(&args);
    }
}

#[cfg(target_os = "linux")]
fn assert_receipt_counts<'a>(
    out: &Path,
    ledger: &str,
    statuses: impl Iterator<Item = &'a String>,
    expected_total: usize,
    expected_not_completed: usize,
    context: &str,
) {
    let summary = fs::read_to_string(out.join("batch_summary.tsv")).unwrap();
    let mut summary_lines = summary.lines();
    let header = summary_lines.next().unwrap();
    assert!(
        header.starts_with("task_id\tstatus\t"),
        "{context}: {header}"
    );
    let mut summary_total = 0usize;
    let mut summary_not_completed = 0usize;
    for row in summary_lines {
        let mut cols = row.split('\t');
        let _id = cols.next().unwrap();
        let status = cols.next().unwrap();
        summary_total += 1;
        if status != "completed" {
            summary_not_completed += 1;
        }
    }
    assert_eq!(
        (summary_total, summary_not_completed),
        (expected_total, expected_not_completed),
        "{context}: batch_summary.tsv"
    );

    let object = |json: Json| journal::Object::from_json(json).unwrap();
    let child = |parent: &journal::Object, key| object(parent.get(key).unwrap().clone());
    let batch_raw = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    let accounting = child(&object(parse_json(&batch_raw).unwrap()), "accounting");
    let manifest_total = accounting.usize("tasks_total").unwrap();
    let manifest_completed = accounting.usize("completed").unwrap();
    let manifest_failed = accounting.usize("failed").unwrap();
    let manifest_cancelled = accounting.usize("cancelled").unwrap();
    assert_eq!(
        manifest_completed + manifest_failed + manifest_cancelled,
        manifest_total,
        "{context}: batch_manifest.json accounting"
    );
    assert_eq!(
        (manifest_total, manifest_failed + manifest_cancelled),
        (expected_total, expected_not_completed),
        "{context}: batch_manifest.json"
    );

    let mut sealed_not_completed = BTreeMap::new();
    let mut committed_not_completed = 0usize;
    let mut committed_total = 0usize;
    let mut finalized_failed = None;
    for line in ledger.lines() {
        let event = child(&object(parse_json(line).unwrap()), "event");
        match event.string("kind").unwrap() {
            "sealed" => {
                let ord = event.usize("ordinal").unwrap();
                let att = event.usize("attempt").unwrap();
                let rec = child(&event, "record");
                sealed_not_completed
                    .insert((ord, att), rec.string("status").unwrap() != "completed");
            }
            "committed" => {
                let ord = event.usize("ordinal").unwrap();
                let att = event.usize("attempt").unwrap();
                committed_total += 1;
                if *sealed_not_completed
                    .get(&(ord, att))
                    .expect("committed seal")
                {
                    committed_not_completed += 1;
                }
            }
            "finalized" => {
                finalized_failed = Some(event.usize("failed").unwrap());
            }
            _ => {}
        }
    }
    assert_eq!(
        (committed_total, committed_not_completed, finalized_failed),
        (
            expected_total,
            expected_not_completed,
            Some(expected_not_completed)
        ),
        "{context}: journal.jsonl"
    );

    let (ds_total, ds_not_completed) = statuses.fold((0, 0), |(n, failed), status| {
        (n + 1, failed + usize::from(status != "Completed"))
    });
    assert_eq!(
        (ds_total, ds_not_completed),
        (expected_total, expected_not_completed),
        "{context}: canonical dataset"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_survives_exit_at_every_journal_boundary() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("fd-screen-canonical-boundaries");
    let dir = &scratch.0;
    let pid = std::process::id();
    let candidate = |n: u32| dir.join(format!("collide-{pid}-{n}"));
    let existing = candidate(0);
    fs::create_dir(&existing).unwrap();
    let sentinel = existing.join("keep.txt");
    fs::write(&sentinel, b"intact").unwrap();
    let owned_inner = {
        use std::os::unix::fs::PermissionsExt;
        let inner = Scratch::new_in(dir, "collide");
        assert_eq!(inner.0, candidate(1));
        assert!(inner.0.is_dir());
        let mode = fs::metadata(&inner.0).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        inner.0.clone()
    };
    assert!(!owned_inner.exists());
    assert_eq!(fs::read(&sentinel).unwrap(), b"intact");
    fs::remove_file(&sentinel).unwrap();
    fs::remove_dir(&existing).unwrap();

    let reference = canonical_resume_args(dir, "reference");
    let failed = run(&reference).unwrap_err();
    let reference_ds = dir.join("reference-ds");
    let baseline = parquet::read_histories(&reference_ds);
    let expected_total = baseline.len();
    let expected_not_completed = baseline.iter().filter(|t| t.status != "Completed").count();
    assert_eq!((expected_total, expected_not_completed), (4, 2));
    let expected_err = format!(
        "{expected_not_completed} of {expected_total} tasks did not complete; see batch_summary.tsv"
    );
    assert_eq!(failed, (1, expected_err.clone()));
    let events = fs::read_to_string(dir.join("reference-out/journal.jsonl")).unwrap();
    assert_receipt_counts(
        &dir.join("reference-out"),
        &events,
        baseline.iter().map(|h| &h.status),
        expected_total,
        expected_not_completed,
        "reference",
    );
    let expected = canonical_projection(&reference_ds);
    assert!(!expected.is_empty());
    assert_eq!(events.matches(r#""kind":"committed""#).count(), 4);

    let crash = |args: &[String], point: &str| {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "screen::tests::canonical_resume_child",
                "--nocapture",
            ])
            .env("FD_TEST_SCREEN_ARGS", args.join("\n"))
            .env("FD_TEST_SCREEN_JOURNAL_CRASH", point)
            .output()
            .unwrap()
    };
    // Journal-wide windows before the first task result are covered by the
    // journal's own boundary test; these are the windows that involve a
    // sealed canonical record, the final dataset or the batch marker.
    let points = [
        "after_observed",
        "before_seal",
        "after_seal",
        "after_task_publication",
        "before_finalized",
        "after_finalized",
        "after_dataset",
        "after_manifest",
    ];
    for point in points {
        let args = canonical_resume_args(dir, point);
        let output = crash(&args, point);
        assert_eq!(output.status.code(), Some(91), "{point}: {output:?}");
        let out = dir.join(format!("{point}-out"));
        let dataset = dir.join(format!("{point}-ds"));
        // The batch completion marker never precedes a finished dataset.
        if out.join("batch_manifest.json").exists() {
            assert!(dataset.join("manifest.json").exists(), "{point}");
        }
        if matches!(point, "before_finalized" | "after_finalized") {
            assert!(!dataset.exists(), "{point}: published before commitment");
            // The staged copy survives the crash and is reused or replaced.
            assert!(
                fs::read_dir(dir).unwrap().any(|entry| entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".fd-stage-")),
                "{point}: no staged dataset"
            );
        }
        let prefix = fs::read(out.join("journal.jsonl")).unwrap_or_default();
        let failed = run(&args).unwrap_err();
        assert_eq!(failed, (1, expected_err.clone()), "{point}");
        let events = fs::read_to_string(out.join("journal.jsonl")).unwrap();
        assert!(events.as_bytes().starts_with(&prefix), "{point}");
        let resumed = parquet::read_histories(&dataset);
        assert_receipt_counts(
            &out,
            &events,
            resumed.iter().map(|h| &h.status),
            expected_total,
            expected_not_completed,
            point,
        );
        // One terminal per task, whatever was interrupted.
        for id in ["good-1", "tiny", "missing", "good-2"] {
            let committed = r#""kind":"committed","ordinal":"#;
            let count = events
                .lines()
                .filter(|line| {
                    line.contains(committed) && line.contains(&format!(r#""task_id":"{id}""#))
                })
                .count();
            assert_eq!(count, 1, "{point}: {id}");
        }
        let actual = canonical_projection(&dataset);
        assert_eq!(actual.len(), expected.len(), "{point}");
        // Attempt history and work are checked below.
        assert_eq!(actual, expected, "{point}");
        let mut interrupted = 0;
        for (got, want) in resumed.iter().zip(&baseline) {
            assert_eq!((&got.task_id, &got.status), (&want.task_id, &want.status));
            let journal = journal_attempt_spent(&events, &got.task_id);
            // A preparation rejection records no attempt for the journal's
            // last one; every other task records one per journal attempt.
            let recorded = journal.len() - usize::from(got.status == "Rejected");
            assert_eq!(got.attempts.len(), recorded, "{point}: {got:?}");
            for (i, (id, ordinal, status, spent)) in got.attempts.iter().enumerate() {
                assert_eq!(id, &format!("{}#attempt-{i}", got.task_id), "{point}");
                assert_eq!(*ordinal, i as u64, "{point}");
                if i + 1 < journal.len() {
                    assert_eq!(status, "Failed", "{point}");
                    assert_eq!(*spent, journal[i], "{point}: {got:?}");
                }
            }
            // Task effort is the checked sum, unknown if any part is.
            let sum = got
                .attempts
                .iter()
                .try_fold(0u64, |sum, a| a.3.and_then(|n| sum.checked_add(n)));
            if !got.attempts.is_empty() {
                assert_eq!(got.work, sum, "{point}: {got:?}");
            }
            // Poses belong to the final attempt of their task.
            let last = format!("{}#attempt-{}", got.task_id, journal.len() - 1);
            assert!(got.poses.iter().all(|(_, attempt)| *attempt == last));
            assert_eq!(got.poses.len(), want.poses.len(), "{point}");
            if journal.len() > 1 {
                interrupted += 1;
                if got.status == "Completed" {
                    // The same seed repeats the same final work.
                    assert_eq!(
                        got.attempts.last().map(|a| a.3),
                        want.attempts.last().map(|a| a.3),
                        "{point}"
                    );
                }
            }
        }
        // Tasks in flight at the crash resume as a later attempt; tasks
        // committed before it are never re-run.
        let in_flight = !matches!(
            point,
            "before_finalized" | "after_finalized" | "after_dataset" | "after_manifest"
        );
        assert_eq!(interrupted > 0, in_flight, "{point}");
        if matches!(point, "after_observed" | "before_seal") {
            // Observed search work without refinement is unknown, not zero.
            for task in resumed.iter().filter(|t| t.attempts.len() > 1) {
                assert_eq!(task.attempts[0].3, None, "{point}");
                assert_eq!(task.work, None, "{point}");
            }
        }
        assert!(out.join("batch_manifest.json").exists(), "{point}");
        let stale: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".fd-stage-"))
            .collect();
        assert!(stale.is_empty(), "{point}: {stale:?}");
    }
    // A lone completed task sealed but not committed: the interrupted
    // attempt is fully observed, so its effort is known and repeats.
    let single = dir.join("single.json");
    let request = fs::read_to_string(dir.join("request.json")).unwrap();
    let first = &request[1..request.find(r#"},{"task_id":"tiny""#).unwrap() + 1];
    fs::write(&single, format!("[{first}]")).unwrap();
    let mut args = canonical_resume_args(dir, "known");
    let at = args.iter().position(|a| a == "--manifest").unwrap() + 1;
    args[at] = single.to_str().unwrap().to_owned();
    let output = crash(&args, "after_task_publication");
    assert_eq!(output.status.code(), Some(91), "{output:?}");
    run(&args).unwrap();
    let known = &parquet::read_histories(&dir.join("known-ds"))[0];
    assert_eq!(known.attempts.len(), 2, "{known:?}");
    let (_, _, status, spent) = &known.attempts[0];
    assert_eq!((status.as_str(), spent.is_some()), ("Failed", true));
    assert_eq!(known.attempts[1].3, *spent, "{known:?}");
    assert_eq!(known.work, spent.map(|n| 2 * n));
    assert!(known
        .poses
        .iter()
        .all(|(_, a)| a == &format!("{}#attempt-1", known.task_id)));
    // No resumed run altered the shared reference dataset.
    assert_eq!(parquet::read_histories(&reference_ds), baseline);
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_without_journal_log_refuses_existing_dataset_before_any_output() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("fd-screen-canonical-headerless");
    let dir = &scratch.0;
    let out = dir.join("headerless-out");
    let dataset = dir.join("headerless-ds");
    // An interrupted header publication leaves only the private directory.
    let private = out.join(".screen-journal");
    fs::create_dir_all(&private).unwrap();
    fs::write(private.join("header-stale"), b"partial").unwrap();
    fs::create_dir(&dataset).unwrap();
    fs::write(dataset.join("keep.txt"), b"prior").unwrap();
    let names = |path: &Path| {
        let mut names: Vec<String> = fs::read_dir(path)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let args = canonical_resume_args(dir, "headerless");
    let (code, message) = run(&args).unwrap_err();
    assert_eq!(code, 2, "{message}");
    assert!(
        message.contains("--parquet-dir must name a new directory"),
        "{message}"
    );
    assert_eq!(names(&out), [".screen-journal"]);
    assert_eq!(names(&private), ["header-stale"]);
    assert_eq!(fs::read(private.join("header-stale")).unwrap(), b"partial");
    assert_eq!(names(&dataset), ["keep.txt"]);
    assert_eq!(fs::read(dataset.join("keep.txt")).unwrap(), b"prior");

    // The same root with an unused destination starts a new journal.
    let mut args = args;
    let at = args.iter().position(|a| a == "--parquet-dir").unwrap() + 1;
    let fresh = dir.join("headerless-fresh-ds");
    args[at] = fresh.to_str().unwrap().to_owned();
    let (code, message) = run(&args).unwrap_err();
    assert_eq!(code, 1, "{message}");
    assert!(out.join("journal.jsonl").is_file());
    assert!(fresh.join("manifest.json").is_file());
    assert_eq!(parquet::read_histories(&fresh).len(), 4);
    assert_eq!(fs::read(dataset.join("keep.txt")).unwrap(), b"prior");
    assert_eq!(names(&dataset), ["keep.txt"]);
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_rejects_inconsistent_staged_terminal_before_journal_commit() {
    use crate::dock::{DockGrid, EnsemblePoses, PreparedDock, RefinementSpend, TotalClock};

    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("fd-screen-canonical-precommit-seal");
    let dir = &scratch.0;
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    let manifest_path = dir.join("two.json");
    let manifest_text = format!(
        "[{},{}]",
        seeded_3ptb_entry(&fixture, "t0", 3),
        seeded_3ptb_entry(&fixture, "t1", 9)
    );
    fs::write(&manifest_path, &manifest_text).unwrap();

    let out_dir = dir.join("out");
    let dataset = dir.join("ds");
    let cli_args = canonical_cli_args(&manifest_path, &out_dir, &dataset);

    {
        let mut cfg = parse_args(&cli_args).unwrap();
        let mut tasks = parse_manifest(&manifest_text, dir, &cfg).unwrap();
        let admitted = parquet_preflight(&tasks, true).unwrap();
        let preview = parquet::Preview::new_canonical(dataset.clone(), admitted).unwrap();
        let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
        let expected: Vec<_> = tasks
            .iter()
            .map(|task| (task.ordinal, task.id.as_str()))
            .collect();
        let journal = journal::Journal::open(&out_dir, &plan, &expected).unwrap();
        parquet::Preview::bind_journal(&preview, journal.run_id()).unwrap();
        cfg.parquet_preview = Some(preview.clone());
        cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));

        let stage_and_capture = |cfg: &ScreenArgs,
                                 base_def: &TaskDef,
                                 attempt: usize,
                                 capture_id: &str|
         -> (TaskDef, TaskRecord) {
            let mut def = base_def.clone();
            def.journal_attempt = attempt;
            let stage = cfg
                .journal
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .stage_path(def.ordinal, attempt);
            def.dock.out_dir = stage.to_string_lossy().into_owned();
            screen_journal::intent(cfg, &def).unwrap();
            let prep = PreparedDock::prepare(&def.dock).unwrap();
            let grid = DockGrid::build_for_dock(&prep, None).unwrap();
            let search_run = prep.search(&grid, None, grid.charge).unwrap();
            let search_evals = search_run.total_evaluations();
            screen_journal::observe(cfg, std::iter::once((&def, search_evals))).unwrap();
            let prior = screen_journal::prior_attempts(cfg, &def).unwrap();
            let mut spend = RefinementSpend::default();
            let summary = parquet::with_task(&preview, capture_id, def.ordinal, &prior, || {
                prep.finish_nodes_with_refinement_spend(
                    grid.nodes(),
                    search_run,
                    "miss",
                    TotalClock::Phases,
                    RefineDirectMode::Rescore,
                    None,
                    EnsemblePoses::Omit,
                    &mut spend,
                )
            })
            .unwrap();
            let row = TaskRecord {
                id: def.id.clone(),
                status: "completed",
                failure_kind: "",
                message: String::new(),
                best_score: Some(summary.best_reported_score),
                modes_written: summary.modes_written,
                total_evaluations: summary.total_evaluations,
                evaluations_complete: true,
                direct_refine_evaluations: summary.direct_refine_evaluations,
                empirical_evaluations: summary.empirical_evaluations,
                cache: Cache::Miss,
                ligand_atoms: Some(prep.ligand_atom_count()),
                torsions: Some(prep.torsion_count()),
                ligand_bucket: ligand_bucket_name(prep.ligand_atom_count(), prep.torsion_count()),
                prepare_ms: 1.0,
                grid_build_ms: 1.0,
                search_ms: 1.0,
                write_ms: 1.0,
                refine_direct_ms: spend.ms,
                empirical_ms: summary.empirical_ms,
                cuda_timings: None,
                total_ms: 4.0 + spend.ms,
                attempts: attempt,
            };
            (def, row)
        };

        let (t0_def, t0_row) = stage_and_capture(&cfg, &tasks[0], 1, "t0");
        screen_journal::commit(&cfg, &t0_def, t0_row, None).unwrap();
        assert!(out_dir.join("tasks/t0/canonical/manifest.json").exists());

        // Attempt 1 has modes_written disagreeing with the staged canonical pose rows.
        let (t1_a1, mut bad_modes) = stage_and_capture(&cfg, &tasks[1], 1, "t1");
        bad_modes.modes_written += 1;
        let err = screen_journal::commit(&cfg, &t1_a1, bad_modes, None)
            .err()
            .expect("inconsistent modes_written must fail before journal commit");
        assert_eq!(err.0, 1);
        assert!(
            err.1
                .contains("staged canonical result disagrees with journal terminal"),
            "{err:?}"
        );

        // Attempt 2 has incomplete effort accounting disagreeing with the staged attempt row.
        let (t1_a2, mut bad_spent) = stage_and_capture(&cfg, &tasks[1], 2, "t1");
        bad_spent.evaluations_complete = false;
        let err = screen_journal::commit(&cfg, &t1_a2, bad_spent, None)
            .err()
            .expect("inconsistent spent work must fail before journal commit");
        assert_eq!(err.0, 1);
        assert!(
            err.1
                .contains("staged canonical result disagrees with journal terminal"),
            "{err:?}"
        );

        // Attempt 3 captured rows under another task id at the same ordinal.
        let (t1_a3, honest_row) = stage_and_capture(&cfg, &tasks[1], 3, "t0");
        let err = screen_journal::commit(&cfg, &t1_a3, honest_row, None)
            .err()
            .expect("mismatched captured task_id must fail before journal commit");
        assert_eq!(err.0, 1);
        assert!(
            err.1
                .contains("staged canonical result disagrees with journal terminal"),
            "{err:?}"
        );

        assert!(!out_dir.join("tasks/t1").exists());
        let locked = cfg.journal.as_ref().unwrap().lock().unwrap();
        assert!(locked.terminal(0).is_some());
        assert!(locked.terminal(1).is_none());
        let raw = fs::read_to_string(out_dir.join("journal.jsonl")).unwrap();
        assert_eq!(
            raw.lines()
                .filter(|l| {
                    l.contains(r#""task_id":"t1""#)
                        && (l.contains(r#""kind":"sealed""#) || l.contains(r#""kind":"committed""#))
                })
                .count(),
            0
        );
    }

    // Resuming recovers committed t0 without rerunning it and completes t1 on attempt 4.
    run(&cli_args).unwrap();
    assert_eq!(result_dataset::validate(&dataset).unwrap(), 4);
    let histories = parquet::read_histories(&dataset);
    assert_eq!(histories.len(), 2);
    assert_eq!(histories[0].task_id, "t0");
    assert_eq!(histories[0].attempts.len(), 1);
    assert_eq!(histories[0].attempts[0].2, "Succeeded");
    assert_eq!(histories[1].task_id, "t1");
    assert_eq!(histories[1].attempts.len(), 4);
    for (retry, attempt) in histories[1].attempts.iter().take(3).enumerate() {
        assert_eq!(
            *attempt,
            (
                format!("t1#attempt-{retry}"),
                retry as u64,
                "Failed".into(),
                None
            )
        );
    }
    assert_eq!(histories[1].attempts[3].0, "t1#attempt-3");
    assert_eq!(histories[1].attempts[3].1, 3);
    assert_eq!(histories[1].attempts[3].2, "Succeeded");
    assert!(histories[1].attempts[3].3.is_some_and(|n| n > 0));
    assert_eq!(histories[1].work, None);
    assert!(histories[1]
        .poses
        .iter()
        .all(|(_, attempt)| attempt == "t1#attempt-3"));
}

#[test]
fn dynamic_windows_keep_manifest_identity_and_worker_cache_after_device_init_failure() {
    let scratch = Scratch::new("fd-window-cache");
    let dir = scratch.0.join("out");
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    let options = [
        "--manifest",
        "unused",
        "--out-dir",
        dir.to_str().unwrap(),
        "--mc-steps",
        "3",
        "--local-evals",
        "32",
        "--exhaustiveness",
        "2",
        "--spacing",
        "1.0",
        "--max-inflight",
        "1",
        "--prep-prefetch",
        "--output-worker",
    ];
    let mut cfg = parse_args(&options.map(str::to_owned)).unwrap();
    // Exercise the actual window driver on the CPU evaluator in this test.
    // CLI device-list validation only permits CUDA.
    cfg.devices = vec![0, 1];
    let defs = ["a", "b", "c", "d"].iter().enumerate().map(|(i, id)| format!(
        r#"{{"task_id":"{id}","seed":{i},"receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
    )).collect::<Vec<_>>();
    let manifest = format!(r#"{{"tasks":[{}]}}"#, defs.join(","));
    let mut tasks = parse_manifest(&manifest, Path::new("."), &cfg).unwrap();
    tasks[1].dock.ligand_path = "missing-window-ligand".into();

    let result = drive_dynamic(&cfg, &tasks, |ordinal| match ordinal {
        0 => Err("simulated initialization failure".into()),
        _ => Ok(None),
    })
    .unwrap();
    assert_eq!(result.assigned_devices, vec![Some(1); 4]);
    assert!(result.credits_released && result.drained);
    assert_eq!(result.stats.grid_cache_misses, 1);
    assert_eq!(result.stats.grid_cache_hits, 2);
    for (index, (row, def)) in result.records.iter().zip(&tasks).enumerate() {
        assert_eq!(row.id, def.id);
        assert_eq!(row.status, if index == 1 { "failed" } else { "completed" });
    }

    let outage = drive_dynamic(&cfg, &tasks, |ordinal| {
        Err(format!("unavailable-{ordinal}"))
    })
    .unwrap();
    assert_eq!(outage.assigned_devices, vec![None; 4]);
    assert!(outage.records.iter().all(|row| row.failure_kind == "device"
        && row.message.contains("unavailable-0")
        && row.message.contains("unavailable-1")));
    let static_outage = drive_multi(&cfg, &tasks, |ordinal| {
        Err(format!("unavailable-{ordinal}"))
    })
    .unwrap();
    assert!(static_outage.credits_released && static_outage.drained);
    assert_eq!(static_outage.records.len(), tasks.len());
    for (row, device) in static_outage
        .records
        .iter()
        .zip(static_outage.assigned_devices)
    {
        assert_eq!(row.failure_kind, "device");
        assert!(row
            .message
            .contains(&format!("unavailable-{}", device.unwrap())));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn packed_readers_share_one_cursor_without_crossing_row_boundaries() {
    let scratch = Scratch::new("fd-packed-readers");
    let base = &scratch.0;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let names = ["rigid_ligand", "two_torsion_ligand"];
    for name in names {
        for ext in ["fdmol", "pdbqt"] {
            let file = format!("{name}.{ext}");
            fs::copy(fixtures.join(&file), base.join(&file)).unwrap();
        }
    }
    let list = base.join("list");
    let root = base.join("pack");
    fs::write(&list, "rigid_ligand.fdmol\ntwo_torsion_ligand.fdmol\n").unwrap();
    crate::prepared_library::run(&[
        "build".into(),
        "--fdmol-list".into(),
        list.display().to_string(),
        "--out".into(),
        root.display().to_string(),
    ])
    .unwrap();
    let library = std::sync::Arc::new(crate::prepared_library::Library::open(&root).unwrap());
    std::thread::scope(|scope| {
        for start in 0..2 {
            let library = &library;
            scope.spawn(move || {
                for turn in 0..32 {
                    let row = (turn + start) % 2;
                    let (ligand, bytes) = library.row(row).unwrap().load().unwrap();
                    assert_eq!(ligand.active_torsion_count, row * 2);
                    assert_eq!(
                        bytes,
                        fs::read(base.join(format!("{}.fdmol", names[row]))).unwrap()
                    );
                }
            });
        }
    });
}

#[test]
fn device_schedule_parses_and_rejects_invalid_modes_before_dispatch() {
    let base = ["--manifest", "m", "--out-dir", "o"].map(str::to_owned);
    for (backend, schedule, expected) in [
        ("cuda", "dynamic", Some(PartitionMode::WorkQueue)),
        ("cuda", "static", Some(PartitionMode::Static)),
        ("cuda", "invalid", None),
        ("cpu", "dynamic", None),
    ] {
        let mut options = base.to_vec();
        options.extend(["--backend", backend, "--device-schedule", schedule].map(str::to_owned));
        assert_eq!(parse_args(&options).ok().map(|cfg| cfg.partition), expected);
    }
    assert_eq!(parse_args(&base).unwrap().partition, PartitionMode::Static);
}

#[test]
fn grid_identity_includes_cuda_ptx_digest_only_for_cuda() {
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    let argv = [
        "--manifest",
        "unused",
        "--out-dir",
        "unused",
        "--backend",
        "cuda",
    ]
    .map(str::to_owned);
    let cfg = parse_args(&argv).unwrap();
    let text = format!(
        r#"{{"tasks":[{{"task_id":"a","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}]}}"#
    );
    let mut dock = parse_manifest(&text, Path::new("."), &cfg)
        .unwrap()
        .remove(0)
        .dock;
    let cuda = PreparedDock::prepare(&dock)
        .unwrap()
        .grid_identity()
        .unwrap();
    let digest = fd_cuda::grid_ptx_sha256();
    assert_eq!(digest.len(), 64);
    assert!(cuda.ends_with(&format!(
        "|backend=cuda-f32|kernels=rust|ptx_sha256={digest}"
    )));

    dock.backend = BackendKind::Cpu;
    let cpu = PreparedDock::prepare(&dock)
        .unwrap()
        .grid_identity()
        .unwrap();
    assert!(cpu.ends_with("|backend=cpu-f64"));
}

#[cfg(target_os = "linux")]
#[test]
fn database_drain_retains_prefix_and_never_acknowledges_before_sync() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for case in [
        "before_checkpoint_sync",
        "before_db_commit_sync",
        "worker",
        "stale",
        "complete",
    ] {
        let tmp = Scratch::new("fd-group-drain");
        let n = if case == "complete" { 33 } else { 3 };
        let mut cfg = parse_args(
            &[
                "--manifest",
                "unused.json",
                "--out-dir",
                tmp.0.to_str().unwrap(),
                "--result-db",
                "--resume",
                "--progress",
                "--profile-stages",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let entries=(0..n).map(|i|format!(r#"{{"task_id":"t{i}","ligand":"l.fdmol","receptor":"r.fdmol","box_json":"b.json"}}"#)).collect::<Vec<_>>();
        let mut tasks = parse_manifest(&format!("[{}]", entries.join(",")), &tmp.0, &cfg).unwrap();
        let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
        for t in &mut tasks {
            t.journal_attempt = 1;
        }
        let listed = tasks
            .iter()
            .map(|t| (t.ordinal, t.id.as_str()))
            .collect::<Vec<_>>();
        let mut j = journal::Journal::open(&tmp.0, &plan, &listed).unwrap();
        j.profile = cfg.recovery_profile.clone();
        cfg.result_db = Some(result_db::resume(&j, &BTreeMap::new()).unwrap());
        cfg.journal = Some(Arc::new(Mutex::new(j)));
        *cfg.progress.as_ref().unwrap().lock().unwrap() = Progress::new(n, 0, 0);
        let config = PipelineConfig {
            target_batch: n,
            max_wait: 0,
            host_items: n,
            output_items: n,
            host_bytes: 65536,
            output_bytes: 65536,
            staging_bytes: 16384,
            alignment: 1,
            seed: 1,
        };
        let mut pipe = StreamingPipeline::new(
            config,
            vec![DeviceCapacity {
                ordinal: 0,
                slots: 1,
                bytes: 65536,
                grid_entries: 1,
            }],
            (0..n as u64).map(TaskId),
        )
        .unwrap();
        for (i, t) in tasks.iter().enumerate() {
            screen_journal::intent(&cfg, t).unwrap();
            let mut spec = placeholder_spec(i);
            spec.key.grid_key = "g".into();
            pipe.admit(spec).unwrap();
            pipe.finish_preparation(TaskId(i as u64), Ok(()), 0)
                .unwrap();
        }
        let load = pipe.start_grid_load(0, "g", 16).unwrap();
        pipe.finish_grid_load(load, Ok(()), 0).unwrap();
        let ticket = pipe.dispatch(0).unwrap().unwrap();
        assert_eq!(ticket.tasks.len(), n);
        let completed = ticket
            .tasks
            .iter()
            .map(|a| (a.id, a.attempt, Ok(())))
            .collect();
        let writes = pipe
            .complete_batch(ticket.id, BatchOutcome::Finished(completed))
            .unwrap();
        screen_journal::observe(&cfg, tasks.iter().map(|t| (t, 0))).unwrap();
        let (tx, rx) = channel();
        let mut queue = OutputQueue::new(Some((sync_channel(1).0, rx)));
        for (i, attempt) in writes.into_iter().enumerate() {
            queue.outstanding.insert(attempt.id, attempt.attempt);
            if i == 2 && case == "worker" {
                tx.send(Err(exec_err("worker error"))).unwrap();
                continue;
            }
            let id = &tasks[attempt.id.0 as usize].id;
            let mut row = TaskRecord::failed(id, "no_valid_pose", "none", Cache::None);
            let mut files = BTreeMap::from([
                ("manifest.json".into(), "{}".into()),
                ("scores.tsv".into(), "header".into()),
            ]);
            if i == 0 {
                row.status = "completed";
                row.failure_kind = "";
                row.best_score = Some(-1.);
                row.modes_written = 1;
                files.insert("poses.sdf".into(), "sdf".into());
                files.insert("poses.pdbqt".into(), "pdbqt".into());
            }
            if i == 2 {
                row = TaskRecord::failed(id, "write", "failed", Cache::None);
            }
            if row.has_artifacts() {
                result_db::append(cfg.result_db.as_ref().unwrap(), &row, &files).unwrap();
            }
            if i == 2 && case == "stale" {
                row.id = "wrong".into();
            }
            tx.send(Ok(WriteAck {
                attempt,
                record: row,
                status: if i == 0 { Ok(()) } else { Err(Failure::Writer) },
                profile: None,
                profile_queue: None,
                profile_finished: None,
                profile_output_claim: None,
                profile_db_append: None,
            }))
            .unwrap();
        }
        let mut records: Vec<_> = (0..n).map(|_| None).collect();
        if case.starts_with("before_") {
            journal::FAIL_AT.with(|p| p.set(Some(case)));
        }
        let res = queue.drain(
            &mut pipe,
            &mut records,
            (&cfg, TaskView::whole(&tasks)),
            false,
        );
        let expected = match case {
            "complete" => {
                assert_eq!(res, Ok(true));
                n
            }
            "worker" | "stale" => {
                assert!(res.unwrap_err().1.contains(case));
                2
            }
            _ => {
                assert!(res.unwrap_err().1.contains(case));
                0
            }
        };
        assert_eq!(records.iter().flatten().count(), expected);
        assert_eq!(
            cfg.progress.as_ref().unwrap().lock().unwrap().done,
            expected
        );
        assert_eq!(pipe.resources().output_items, n - expected);
        let map = cfg.recovery_profile.0.as_ref().unwrap().lock().unwrap();
        assert_eq!(
            map.get("journal_commit_sync").map_or(0, |s| s.count),
            expected.div_ceil(32) as u64
        );
        assert_eq!(
            map.get("checkpoint_sync").map_or(0, |s| s.count),
            u64::from(case != "before_checkpoint_sync")
        );
        drop(map);
        drop(cfg);
        let j = journal::Journal::open(&tmp.0, &plan, &listed).unwrap();
        let restored = tasks
            .iter()
            .filter_map(|t| {
                j.terminal(t.ordinal)
                    .map(|r| (t.ordinal, screen_journal::decode(r).unwrap()))
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            restored.len(),
            if case == "before_db_commit_sync" {
                n
            } else {
                expected
            }
        );
        result_db::resume(&j, &restored).unwrap();
    }
}

#[test]
fn failed_preparation_defers_while_write_holds_credits_then_completes() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::sync::Arc;
    use std::time::Duration;

    const BUDGET: u64 = 64 << 20;
    let fixtures = format!(
        "{}/../../fixtures/pdb_complexes/3ptb",
        env!("CARGO_MANIFEST_DIR")
    );
    let scratch = Scratch::new("fd-screen-bp");
    let out = &scratch.0;
    let task = |id: &str| {
        format!(
            r#"{{"task_id": "{id}", "receptor": "{fixtures}/receptor.fdmol", "ligand": "{fixtures}/ligand.fdmol", "box_json": "{fixtures}/box.json"}}"#
        )
    };
    let argv: Vec<String> = [
        "--manifest",
        "unused.json",
        "--out-dir",
        out.to_str().unwrap(),
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "3",
        "--local-evals",
        "32",
        "--num-modes",
        "3",
        "--spacing",
        "1.0",
        "--max-inflight",
        "2",
        "--host-budget-mib",
        "64",
        "--output-worker",
        "--profile-stages",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let cfg = parse_args(&argv).unwrap();
    let text = format!("{{\"tasks\": [{}, {}]}}", task("good"), task("bad"));
    let tasks = parse_manifest(&text, Path::new("."), &cfg).unwrap();

    // The writer withholds its acknowledgement until the failed
    // preparation has been handed to admission. Credits are released only
    // by the main thread's `drain`, which runs before admission, so the
    // placeholder admission must meet `Backpressure`.
    let write_started = Arc::new(AtomicBool::new(false));
    let prep_delivered = Arc::new(AtomicBool::new(false));
    let wait_for = |flag: &AtomicBool| {
        for _ in 0..3000 {
            if flag.load(SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for the admission handshake");
    };
    let outcome = std::thread::scope(|scope| {
        let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
        let (acks_tx, acks_rx) = channel::<WorkerReply>();
        let (started, delivered) = (write_started.clone(), prep_delivered.clone());
        let worker = scope.spawn(move || {
            while let Ok(job) = jobs_rx.recv() {
                started.store(true, SeqCst);
                wait_for(&delivered);
                if acks_tx.send(finish_job(job)).is_err() {
                    break;
                }
            }
        });
        let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));
        let (started, delivered) = (write_started.clone(), prep_delivered.clone());
        let outcome = drive_loop(
            &cfg,
            TaskView::whole(&tasks),
            None,
            &mut WorkerGrids::default(),
            |index, may_block| {
                if index == 0 {
                    let (result, ms) =
                        prepare_one(0, &tasks[0], false, 0, &mut Default::default()).unwrap();
                    // The in-flight write owns the whole output byte budget.
                    let result = result.map(|(p, key, grid_bytes, mut spec)| {
                        spec.work.output_bytes = BUDGET;
                        (p, key, grid_bytes, spec)
                    });
                    return Ok(Some((result, ms)));
                }
                if !may_block && !started.load(SeqCst) {
                    return Ok(None);
                }
                wait_for(&started);
                delivered.store(true, SeqCst);
                Ok(Some((Err((1, "missing receptor".to_owned())), 0.0)))
            },
            &mut queue,
            None,
        );
        drop(queue);
        worker.join().unwrap();
        outcome
    })
    .unwrap();
    drop(scratch);

    assert!(outcome.stats.prep_backpressure_deferrals >= 1);
    assert!(outcome.credits_released && outcome.drained);
    assert_eq!(outcome.records.len(), 2);
    assert_eq!(outcome.records[0].status, "completed");
    assert_eq!(outcome.records[1].failure_kind, "preparation");
    let profile = &outcome.stats.stage_profile;
    for stage in [
        "grid_pose_records",
        "artifact_format",
        "artifact_publish_hash",
        "run_manifest",
        "output_submit_to_writer_start",
        "threaded_submit_call",
        "writer_finish_to_ack",
        "writer_commit_ack",
    ] {
        assert!(profile.contains_key(stage), "missing {stage}");
    }
    assert!(!profile.contains_key("resident_candidate_selection"));
}

#[test]
fn failed_search_timing_and_artifact_order_are_preserved() {
    assert_eq!(TASK_ARTIFACTS[0], "manifest.json");
    assert_eq!(failed_search_total_ms(1.5, 2.0, 0.25), 3.75);
    assert!(failed_search_total_ms(1.0, 1.0, 0.0) > 0.0);
    assert!(checked_effort_for_backend(BackendKind::Cuda, 1, 1, 4_294_967_296).is_err());
    assert!(checked_effort_for_backend(BackendKind::Cpu, 1, 1, 4_294_967_296).is_ok());
}

#[test]
fn large_cuda_workspace_exceeds_device_budget_and_budget_overflow_is_rejected() {
    let bytes =
        fd_cuda::GpuLocalOptWorkspace::estimate_workspace_device_bytes(16384, 300, 250, 300, 1000)
            .unwrap();
    assert!(bytes + DEVICE_TASK_OVERHEAD_BYTES > DEVICE_BUDGET_BYTES);
    let err = checked_effort(2, 9_007_199_254_740_992, 9_007_199_254_740_992).unwrap_err();
    assert_eq!(err.0, 2);
    // 2 chains * (3 proposals + 5 init attempts) * 32 evals.
    assert_eq!(checked_effort(2, 3, 32).unwrap(), (6, 512));
    // FD-009 3ptb/opt01 regression: observed 17,601 > 8 * 17 * 128.
    let (_, evals) = checked_effort(8, 16, 128).unwrap();
    assert!(evals >= 17_601, "{evals}");
}

#[test]
fn manifest_reader_stops_at_cap_plus_one() {
    let endless = std::io::repeat(b' ');
    let err = read_manifest_bounded(endless, 16, "m").unwrap_err();
    assert_eq!(err.0, 2);
    let mut taken = 0u64;
    struct Counting<'a>(&'a mut u64);
    impl std::io::Read for Counting<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            buf.fill(b' ');
            *self.0 += buf.len() as u64;
            Ok(buf.len())
        }
    }
    let _ = read_manifest_bounded(Counting(&mut taken), 16, "m");
    assert!(taken <= 16 + 1 + 8192, "read {taken} bytes past the cap");
    assert_eq!(read_manifest_bounded(&b"{}"[..], 2, "m").unwrap(), "{}");
}

#[test]
fn integer_tokens_stay_exact_and_floats_are_rejected() {
    let exact = parse_json("9007199254740993").unwrap();
    assert_eq!(
        get_u64(&exact, "seed", 0, true).unwrap(),
        9_007_199_254_740_993
    );
    for bad in ["1.5", "1e5", "-1", "18446744073709551616"] {
        let v = parse_json(bad).unwrap();
        assert!(get_u64(&v, "seed", 0, true).is_err(), "{bad}");
        assert!(get_usize(&v, "mc_steps", 0, false).is_err(), "{bad}");
    }
    let v = parse_json("[1, 2.5, -3]").unwrap();
    assert!(json_vec3(&v, "center", 0).is_ok());
}

#[test]
fn json_numbers_follow_strict_grammar() {
    for bad in [
        "01", "-01", "1.", "1e", "1e+", "-", "- 1", "+1", ".5", "--1", "1.e3",
    ] {
        assert!(parse_json(bad).is_err(), "{bad}");
    }
    for good in [
        "0",
        "-0.5",
        "12",
        "9007199254740993",
        "1e-3",
        "1E+2",
        "0.25e1",
    ] {
        assert!(parse_json(good).is_ok(), "{good}");
    }
}

#[test]
fn json_parser_accepts_manifest_shapes_and_rejects_malformed_input() {
    let value = parse_json(r#"{"a": [1, -2.5e1, "xé\n"], "b": {"c": null}, "d": true}"#).unwrap();
    assert!(matches!(value, Json::Object(ref f) if f.len() == 3));
    for bad in [
        "",
        "{",
        r#"{"a": 1,}"#,
        r#"{"a": 1, "a": 2}"#,
        "[1 2]",
        r#"{"a": "\x"}"#,
        "[1] trailing",
        "[NaN]",
        r#""\ud800""#,
        r#""\u+061""#,
    ] {
        assert!(parse_json(bad).is_err(), "{bad}");
    }
}

#[test]
fn task_ids_and_paths_cannot_escape() {
    for good in ["a", "t-1", "3ptb.run_2"] {
        assert!(valid_task_id(good), "{good}");
    }
    for bad in ["", ".", "..", "a/b", "a b", "../x", &"x".repeat(65)] {
        assert!(!valid_task_id(bad), "{bad}");
    }
    let base = Path::new("/work/m");
    assert!(resolve_path(base, "rec/a.fdmol", "receptor", 0).is_ok());
    assert!(resolve_path(base, "../a.fdmol", "receptor", 0).is_err());
    assert!(resolve_path(base, "a/../../b", "receptor", 0).is_err());
    assert!(resolve_path(base, "", "receptor", 0).is_err());
    assert_eq!(
        resolve_path(base, "/abs/a.fdmol", "receptor", 0).unwrap(),
        "/abs/a.fdmol"
    );
}

#[test]
fn manifest_validation_rejects_duplicates_unknown_keys_and_bad_boxes() {
    let args = parse_args(&[
        "--manifest".into(),
        "m.json".into(),
        "--out-dir".into(),
        "out".into(),
    ])
    .unwrap();
    let base = Path::new(".");
    let task = |extra: &str| {
        format!(
            r#"{{"task_id": "t", "receptor": "r", "ligand": "l", "box": {{"center": [0,0,0], "size": [9,9,9]}}{extra}}}"#
        )
    };
    let ok = format!(
        r#"{{"tasks": [{}]}}"#,
        task(r#", "seed": 7, "mc_steps": "auto", "local_evals": "auto""#)
    );
    let tasks = parse_manifest(&ok, base, &args).unwrap();
    assert_eq!(tasks[0].dock.seed, 7);
    assert_eq!(tasks[0].dock.mc_steps, BudgetValue::Auto);
    assert_eq!(tasks[0].dock.local_evals, BudgetValue::Auto);
    assert!(tasks[0].dock.out_dir.ends_with("tasks/t"));
    let dup = format!(r#"{{"tasks": [{}, {}]}}"#, task(""), task(""));
    assert!(parse_manifest(&dup, base, &args)
        .err()
        .unwrap()
        .1
        .contains("duplicate"));
    for bad in [
        format!(r#"{{"tasks": [{}]}}"#, task(r#", "color": 1"#)),
        format!(r#"{{"tasks": [{}]}}"#, task(r#", "box_json": "b.json""#)),
        format!(r#"{{"tasks": [{}]}}"#, task(r#", "mc_steps": 0"#)),
        format!(r#"{{"tasks": [{}]}}"#, task(r#", "mc_steps": "5""#)),
        r#"{"tasks": []}"#.to_owned(),
        r#"{"tasks": [{"task_id": "t", "ligand": "l", "box_json": "b"}]}"#.to_owned(),
        r#"{"tasks": [{"task_id": "../t", "receptor": "r", "ligand": "l", "box_json": "b"}]}"#
            .to_owned(),
    ] {
        assert_eq!(
            parse_manifest(&bad, base, &args).err().unwrap().0,
            2,
            "{bad}"
        );
    }
}

fn manifest_args() -> ScreenArgs {
    parse_args(&["--manifest", "m.json", "--out-dir", "out"].map(String::from)).unwrap()
}

#[test]
fn screen_pose_selection_reaches_each_task_and_batch_configuration() {
    let cfg = parse_args(
        &[
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--pose-ranking",
            "default",
            "--rmsd-cutoff",
            "1.25",
            "--energy-window",
            "0",
        ]
        .map(String::from),
    )
    .unwrap();
    let rows = [synthetic_task("a", ""), synthetic_task("b", "")];
    let tasks = parse_manifest(&format!("[{}]", rows.join(",")), Path::new("."), &cfg).unwrap();
    assert_eq!(tasks.len(), 2);
    for task in &tasks {
        let selection = task.dock.opt_ins.pose_selection;
        assert_eq!(selection.rmsd_cutoff_angstrom, Some(1.25));
        assert_eq!(selection.energy_window_kcal_mol, Some(0.0));
    }
    let outcome = Outcome {
        records: tasks
            .iter()
            .map(|task| TaskRecord::failed(&task.id, "search", "failed", Cache::Miss))
            .collect(),
        assigned_devices: vec![None; tasks.len()],
        stats: Stats::default(),
        credits_released: true,
        drained: false,
    };
    let telemetry = summarize_telemetry(&outcome, 1.0);
    let report = format_batch_json(&cfg, &tasks, &outcome, &telemetry, 1.0);
    assert!(report.contains(&format!(
        r#""pose_selection": {}"#,
        cfg.pose_selection.metadata_json()
    )));
    let defaults = manifest_args();
    assert!(defaults.pose_selection.is_default());
    let report = format_batch_json(&defaults, &tasks, &outcome, &telemetry, 1.0);
    assert!(!report.contains("pose_selection"));
}

#[test]
fn screen_pose_selection_errors_precede_input_io() {
    let scratch = Scratch::new("fd-screen-selection-errors");
    let base = [
        "--manifest".to_owned(),
        scratch.0.join("missing.json").display().to_string(),
        "--out-dir".to_owned(),
        scratch.0.join("out").display().to_string(),
        "--ligand-library".to_owned(),
        scratch.0.join("missing-library").display().to_string(),
    ];
    for (flags, expected) in [
        (&["--rmsd-cutoff", "0"][..], "--rmsd-cutoff"),
        (&["--energy-window", "NaN"], "--energy-window"),
        (&["--energy-window", "-1"], "--energy-window"),
        (&["--rmsd-cutoff", "1", "--resume"], "fresh unsharded run"),
        (
            &[
                "--energy-window",
                "0",
                "--shard-index",
                "0",
                "--shard-count",
                "2",
            ],
            "fresh unsharded run",
        ),
        (
            &["--rmsd-cutoff", "1", "--parquet-dir", "dataset"],
            "fresh unsharded run",
        ),
        (
            &["--energy-window", "0", "--result-schema", "v1"],
            "fresh unsharded run",
        ),
        (&["--energy-window", "0", "--result-db"], "--result-db"),
        (
            &["--rmsd-cutoff", "1", "--result-db", "--pose-store", "dof"],
            "--result-db",
        ),
        (
            &["--rmsd-cutoff", "1", "--pose-ranking", "empirical-core-v1"],
            "default --pose-ranking",
        ),
        (
            &[
                "--energy-window",
                "0",
                "--backend",
                "cuda",
                "--search-strategy",
                "lga",
                "--device-diversity",
            ],
            "--device-diversity",
        ),
    ] {
        let mut args = base.to_vec();
        args.extend(flags.iter().map(|flag| flag.to_string()));
        let (code, message) = run(&args).unwrap_err();
        assert_eq!(code, 2, "{flags:?}: {message}");
        assert!(message.contains(expected), "{flags:?}: {message}");
    }
    assert!(!scratch.0.join("out").exists());
}

fn synthetic_task(id: &str, extra: &str) -> String {
    format!(r#"{{"task_id": "{id}", "receptor": "r", "ligand": "l", "box_json": "b"{extra}}}"#)
}

#[test]
fn sharded_plan_matches_full_materialization() {
    let scratch = Scratch::new("fd-screen-shard-plan");
    let dir = scratch.0.as_path();
    let args = |count: &str, index: &str| {
        let mut cfg = parse_args(
            &[
                "--manifest",
                "m.json",
                "--out-dir",
                "out",
                "--shard-count",
                count,
                "--shard-index",
                index,
            ]
            .map(String::from),
        )
        .unwrap();
        cfg.backend = BackendKind::Cpu;
        cfg
    };
    let rows = |seeds: [u64; 5], ligand: &str| {
        let rows: Vec<_> = seeds
            .iter()
            .enumerate()
            .map(|(i, seed)| {
                let ligand = if i == 1 { ligand } else { "l" };
                format!(
                    r#"{{"task_id": "t{i}", "receptor": "r", "ligand": "{ligand}", "box_json": "b", "seed": {seed}}}"#
                )
            })
            .collect();
        format!("[{}]", rows.join(","))
    };
    fs::write(dir.join("off"), b"one").unwrap();
    let select = |text: &str, count: &str, index: &str| {
        let cfg = args(count, index);
        let total = count_manifest(text, dir, &cfg).unwrap();
        let (plan, own) = screen_journal::plan_shard(&cfg, text, dir, total).unwrap();
        let mut all = parse_manifest(text, dir, &cfg).unwrap();
        let full = screen_journal::plan(&cfg, &mut all).unwrap();
        assert_eq!((total, plan.total), (all.len(), full.total));
        assert_eq!(plan.digest, full.digest);
        let expected: Vec<_> =
            fd_optim::slurm_shard::shard_indices(total, cfg.shard_count, cfg.shard_index)
                .unwrap()
                .map(|i| &all[i])
                .collect();
        assert_eq!(own.len(), expected.len());
        for (a, b) in own.iter().zip(expected) {
            assert_eq!(
                (&a.id, a.ordinal, a.dock.seed),
                (&b.id, b.ordinal, b.dock.seed)
            );
            assert_eq!(a.dock.out_dir, b.dock.out_dir);
            assert!(a.input_identity.is_some());
            assert_eq!(a.input_identity, b.input_identity);
        }
        (
            plan.digest,
            own.iter().map(|t| t.ordinal).collect::<Vec<_>>(),
        )
    };
    let base = rows([1, 2, 3, 4, 5], "l");
    // Shard 0 of 2 owns rows 0, 2, 4; shard 6 of 7 owns none of five rows.
    assert_eq!(select(&base, "2", "0").1, [0, 2, 4]);
    assert_eq!(select(&base, "2", "1").1, [1, 3]);
    assert!(select(&base, "7", "6").1.is_empty());
    // Off-shard changes (seed or input bytes of row 1) move the global digest only.
    let (digest, _) = select(&base, "2", "0");
    let seeded = rows([1, 9, 3, 4, 5], "l");
    assert_ne!(select(&seeded, "2", "0").0, digest);
    let off = dir.join("off").to_string_lossy().into_owned();
    let on_disk = rows([1, 2, 3, 4, 5], &off);
    let (before, _) = select(&on_disk, "2", "0");
    fs::write(dir.join("off"), b"two").unwrap();
    assert_ne!(select(&on_disk, "2", "0").0, before);
}

#[test]
fn canonical_screen_late_manifest_mismatch_fails_before_publication() {
    let scratch = Scratch::new("fd-screen-late-mismatch");
    let dataset = scratch.0.join("dataset");
    let cfg = manifest_args();
    let rows = format!("[{}, {}]", synthetic_task("a", ""), synthetic_task("b", ""));
    let tasks = parse_manifest(&rows, Path::new("."), &cfg).unwrap();
    // Processing the first record would fail on its missing captured run.
    let mut first = TaskRecord::failed("a", "search", "", Cache::None);
    first.status = "completed";
    let mut records = [
        first,
        TaskRecord::failed("other", "search", "", Cache::None),
    ];
    let publish = |records: &[TaskRecord]| {
        let preview = parquet::Preview::new_canonical(dataset.clone(), Default::default());
        publish_parquet(preview.unwrap(), &cfg, &tasks, records, false)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        publish(&records),
        "screen terminal record does not match its manifest task"
    );
    assert_eq!(
        publish(&records[..1]),
        "screen terminal records do not cover the manifest"
    );
    records[1].id = "b".to_owned();
    assert_eq!(
        publish(&records),
        "task 'a': canonical publication invariant violated: no captured run record"
    );
    assert!(!dataset.exists());
}

#[test]
fn manifest_forms_keep_identity_order_and_exact_values() {
    let cfg = manifest_args();
    // A JSON-escaped accent and surrogate pair beside raw UTF-8.
    let ligand = format!(r#""{b}u00e9-{b}ud83d{b}ude00-리""#, b = '\\');
    let rows = format!(
        "[{}, {}]",
        synthetic_task("a", r#", "seed": 9007199254740993"#),
        synthetic_task("b", r#", "seed": 18446744073709551615"#).replace(r#""l""#, &ligand),
    );
    let schema = format!(r#""schema_version": "{MANIFEST_SCHEMA}""#);
    for text in [
        rows.clone(),
        format!(r#"{{"tasks": {rows}}}"#),
        format!(r#"{{{schema}, "tasks": {rows}}}"#),
        format!(r#" {{"tasks": {rows}, {schema}}} "#),
    ] {
        let tasks = parse_manifest(&text, Path::new("."), &cfg).unwrap();
        let seen: Vec<_> = tasks
            .iter()
            .map(|t| (t.id.as_str(), t.ordinal, t.dock.seed))
            .collect();
        assert_eq!(seen, [("a", 0, 9_007_199_254_740_993), ("b", 1, u64::MAX)]);
        assert!(tasks[1].dock.ligand_path.ends_with("é-😀-리"));
    }
}

#[test]
fn manifest_syntax_errors_cover_the_whole_document_first() {
    let cfg = manifest_args();
    let good = synthetic_task("a", "");
    let valid = format!(r#"{{"tasks": [{good}], "schema_version": "{MANIFEST_SCHEMA}"}}"#);
    let mut documents: Vec<String> = (0..valid.len()).map(|n| valid[..n].to_owned()).collect();
    // An invalid first task or root key never hides later invalid syntax.
    for head in ["[0", r#"{"tasks": [0"#, r#"{"x": 0, "tasks": [0"#] {
        for tail in [
            "",
            ",",
            ",]",
            ", 01]",
            "] x",
            "]} x",
            r#", {"k": 1, "k": 2}]"#,
            r#"], "tasks": []}"#,
            r#"], "x": 1, "x": 2}"#,
        ] {
            documents.push(format!("{head}{tail}"));
        }
    }
    // Nesting limits, one level deeper under the object form.
    for levels in 28..36 {
        let nest = format!("{}{}", "[".repeat(levels), "]".repeat(levels));
        documents.push(format!("[{nest}]"));
        documents.push(format!(r#"{{"tasks": [{nest}]}}"#));
        documents.push(format!(r#"{{"x": {nest}}}"#));
        documents.push(nest);
    }
    for text in documents {
        let (code, message) = parse_manifest(&text, Path::new("."), &cfg).err().unwrap();
        assert_eq!(code, 2, "{text}");
        match parse_json(&text) {
            Err(e) => assert_eq!(message, format!("m.json: invalid JSON: {e}"), "{text}"),
            Ok(_) => assert!(!message.contains("invalid JSON"), "{text}: {message}"),
        }
    }
}

#[test]
fn manifest_shape_and_count_errors_precede_task_errors() {
    let cfg = manifest_args();
    let error = |text: &str| parse_manifest(text, Path::new("."), &cfg).err().unwrap().1;
    let late = format!("[{}, 0]", synthetic_task("a", ""));
    assert_eq!(error(&late), "task #1: must be an object");
    let repeated = synthetic_task("a", "");
    assert_eq!(
        error(&format!("[{repeated}, {repeated}, 0]")),
        "duplicate task_id 'a'"
    );
    for (text, expected) in [
        (
            r#"{"tasks": [0], "x": 1, "schema_version": 1}"#,
            "unknown manifest key 'x'",
        ),
        (r#"{"schema_version": 1, "x": 1}"#, "schema_version must be"),
        (r#"{"tasks": 5}"#, "unknown manifest key 'tasks'"),
        (r#"{"tasks": [0], "x": 1}"#, "unknown manifest key 'x'"),
        (r#"{}"#, "missing 'tasks' array"),
        (r#"5"#, "manifest must be an object"),
        (r#""[]""#, "manifest must be an object"),
        (r#"[]"#, "manifest has no tasks"),
        (r#"{"tasks": []}"#, "manifest has no tasks"),
    ] {
        assert!(error(text).contains(expected), "{text}: {}", error(text));
    }
    let rows = |n: usize| format!("[{}0]", "0,".repeat(n - 1));
    assert_eq!(error(&rows(MAX_TASKS)), "task #0: must be an object");
    let excess = rows(MAX_TASKS + 1);
    let expected = format!("m.json: more than {MAX_TASKS} tasks");
    assert_eq!(error(&excess), expected);
    assert_eq!(error(&format!(r#"{{"tasks": {excess}}}"#)), expected);
}

#[test]
fn ligand_bucket_classification_and_telemetry_accounting() {
    assert_eq!(ligand_bucket_name(12, 1), "le16_t0-2");
    assert_eq!(ligand_bucket_name(19, 6), "17-32_t3-7");
    assert_eq!(ligand_bucket_name(49, 14), "33-64_t8-15");
    assert_eq!(ligand_bucket_name(39, 16), "33-64_t16+");
    assert_eq!(ligand_bucket_name(70, 20), "65+_t16+");

    let records = vec![
        TaskRecord {
            id: "t1".to_owned(),
            status: "completed",
            failure_kind: "",
            message: String::new(),
            best_score: Some(-6.0),
            modes_written: 3,
            total_evaluations: 1000,
            evaluations_complete: true,
            direct_refine_evaluations: 30,
            empirical_evaluations: 12,
            cache: Cache::Miss,
            ligand_atoms: Some(12),
            torsions: Some(1),
            ligand_bucket: ligand_bucket_name(12, 1),
            prepare_ms: 2.0,
            grid_build_ms: 50.0,
            search_ms: 40.0,
            write_ms: 8.0,
            refine_direct_ms: 6.0,
            empirical_ms: 5.0,
            cuda_timings: Some(CudaTaskTimings {
                kernel_ms: 35.0,
                htod_ms: 0.5,
                dtoh_ms: 0.5,
                grid_kernel_ms: 48.0,
            }),
            total_ms: 100.0,
            attempts: 1,
        },
        TaskRecord {
            id: "t2".to_owned(),
            status: "completed",
            failure_kind: "",
            message: String::new(),
            best_score: Some(-6.1),
            modes_written: 3,
            total_evaluations: 1000,
            evaluations_complete: true,
            direct_refine_evaluations: 0,
            empirical_evaluations: 0,
            cache: Cache::Hit,
            ligand_atoms: Some(12),
            torsions: Some(1),
            ligand_bucket: ligand_bucket_name(12, 1),
            prepare_ms: 2.0,
            grid_build_ms: 0.0,
            search_ms: 40.0,
            write_ms: 8.0,
            refine_direct_ms: 0.0,
            empirical_ms: 0.0,
            cuda_timings: Some(CudaTaskTimings {
                kernel_ms: 35.0,
                htod_ms: 0.5,
                dtoh_ms: 0.5,
                grid_kernel_ms: 0.0,
            }),
            total_ms: 50.0,
            attempts: 1,
        },
    ];
    let assigned_devices = vec![None; records.len()];
    let outcome = Outcome {
        records,
        assigned_devices,
        stats: Stats {
            grid_cache_hits: 1,
            grid_cache_misses: 1,
            grid_build_ms: 50.0,
            batches: 1,
            max_batch_tasks: 2,
            ..Stats::default()
        },
        credits_released: true,
        drained: true,
    };
    let t = summarize_telemetry(&outcome, 160.0);
    assert!((t.prepare_ms_total - 4.0).abs() < 1e-9);
    assert!((t.grid_build_ms_total - 50.0).abs() < 1e-9);
    assert!((t.search_ms_total - 80.0).abs() < 1e-9);
    assert!((t.write_ms_total - 16.0).abs() < 1e-9);
    // Empirical work and time are kept apart from search and direct refine.
    assert!((t.empirical_ms_total - 5.0).abs() < 1e-9);
    assert_eq!(t.empirical_evaluations, 12);
    assert_eq!(t.total_evaluations, 2000);
    assert_eq!(t.direct_refine_evaluations, 30);
    assert!((t.refine_direct_ms_total - 6.0).abs() < 1e-9);
    assert!((t.search_ms_total - 80.0).abs() < 1e-9);
    assert!(t.has_empirical());
    assert!((t.task_phases_ms_total - 150.0).abs() < 1e-9);
    assert!((t.pipeline_overhead_ms - 10.0).abs() < 1e-9);
    assert!((t.cuda_kernel_ms_total - 70.0).abs() < 1e-9);
    assert!((t.cuda_grid_kernel_ms_total - 48.0).abs() < 1e-9);
    assert_eq!(t.total_evaluations, 2000);
    assert_eq!(t.direct_refine_evaluations, 30);
    assert!((t.refine_direct_ms_total - 6.0).abs() < 1e-9);
    assert_eq!(t.buckets.len(), 1);
    assert_eq!(t.buckets[0].direct_refine_evaluations, 30);
    assert!((t.buckets[0].refine_direct_ms_total - 6.0).abs() < 1e-9);
    let b = &t.buckets[0];
    assert_eq!(b.bucket, "le16_t0-2");
    assert_eq!(b.grid_cache_hits, 1);
    assert_eq!(b.grid_cache_misses, 1);
    assert!((b.mean_task_ms - 75.0).abs() < 1e-9);
    assert!((b.max_task_ms - 100.0).abs() < 1e-9);
}

struct ThreeBytes(fs::File);

impl std::io::Write for ThreeBytes {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(&buf[..buf.len().min(3)])
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

#[test]
fn streamed_screen_reports_match_the_formatted_strings_byte_for_byte() {
    let scratch = Scratch::new("fd-screen-stream-parity");
    let dir = &scratch.0;
    let cfg =
        parse_args(&["--manifest", "m", "--out-dir", "o", "--profile-stages"].map(str::to_owned))
            .unwrap();
    let input = r#"{"tasks":[
        {"task_id":"ok","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}},
        {"task_id":"bad","receptor":"r\"x","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
    let tasks = parse_manifest(input, Path::new("."), &cfg).unwrap();
    let mut done = TaskRecord::failed("ok", "none", "", Cache::Hit);
    done.status = "completed";
    done.best_score = Some(f64::NAN);
    done.modes_written = 2;
    done.total_ms = 1.0005;
    done.cuda_timings = Some(CudaTaskTimings {
        kernel_ms: 1.5,
        htod_ms: 0.25,
        dtoh_ms: 0.125,
        grid_kernel_ms: f64::INFINITY,
    });
    let mut bad = TaskRecord::failed("bad", "search", "tab\there\nnew\u{7f}é 한", Cache::Miss);
    bad.best_score = Some(-7.25);
    bad.total_ms = f64::NAN;
    let outcome = Outcome {
        records: vec![done, bad],
        assigned_devices: vec![Some(1), None],
        stats: Stats {
            stage_profile: [("search", Duration::from_micros(1234))].into(),
            ..Stats::default()
        },
        credits_released: true,
        drained: false,
    };
    let telemetry = summarize_telemetry(&outcome, 30.0);
    let summary = format_summary_tsv(&tasks, &outcome.records);
    let manifest = format_batch_json(&cfg, &tasks, &outcome, &telemetry, 30.0);
    assert!(summary.contains("\tNA\t") || summary.contains("0.000000"));
    assert!(summary.contains("tab here new\u{20}é 한"));
    publish_streamed(dir, "batch_summary.tsv", |out| {
        write_summary_tsv(out, &tasks, &outcome.records, false)
    })
    .unwrap();
    publish_streamed(dir, "batch_manifest.json", |out| {
        write_batch_json(out, &cfg, &tasks, &outcome, &telemetry, 30.0);
        Ok(())
    })
    .unwrap();
    assert_eq!(
        fs::read(dir.join("batch_summary.tsv")).unwrap(),
        summary.as_bytes()
    );
    assert_eq!(
        fs::read(dir.join("batch_manifest.json")).unwrap(),
        manifest.as_bytes()
    );
    for (name, expected) in [("short.tsv", &summary), ("short.json", &manifest)] {
        stream_atomic_artifact(
            dir,
            name,
            ThreeBytes,
            |from, to| fs::rename(from, to),
            |out| out.write_str(expected),
        )
        .unwrap();
        assert_eq!(fs::read(dir.join(name)).unwrap(), expected.as_bytes());
    }
    assert!(fs::read_dir(dir).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".tmp.")
    }));
}

#[test]
fn nearest_rank_p95_matches_sorted_reference_bit_exactly() {
    let pool = [
        0.0,
        -0.0,
        1.5,
        1.5,
        -2.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        7.25,
        1e-300,
        -1e-300,
        3.0,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for n in [0usize, 1, 2, 19, 20, 21, 39, 40, 41, 100, 257] {
        for _ in 0..8 {
            let mut values: Vec<f64> = (0..n).map(|_| pool[next() % pool.len()]).collect();
            let mut reference: Vec<f64> = values.iter().copied().map(finite).collect();
            reference.sort_by(f64::total_cmp);
            let expected = if n == 0 {
                0.0
            } else {
                reference[(((n as f64) * 0.95).ceil() as usize - 1).min(n - 1)]
            };
            let got = nearest_rank_p95(&mut values, |v| finite(*v));
            assert_eq!(got.to_bits(), expected.to_bits(), "n={n}");
        }
    }
}

#[test]
fn summarize_telemetry_bucket_p95_and_max_follow_total_cmp() {
    let totals = [
        f64::NAN,
        -0.0,
        0.0,
        5.0,
        2.0,
        f64::INFINITY,
        9.0,
        1.0,
        -3.0,
        4.0,
        9.0,
        7.0,
        6.0,
        8.0,
        3.0,
        0.5,
        2.5,
        3.5,
        1.5,
        4.5,
        -1.0,
    ];
    let records: Vec<TaskRecord> = totals
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut r = TaskRecord::failed(&format!("t{i}"), "search", "x", Cache::None);
            r.ligand_bucket = ligand_bucket_name(12, 1);
            r.total_ms = *t;
            r
        })
        .collect();
    let outcome = Outcome {
        assigned_devices: vec![None; records.len()],
        records,
        stats: Stats::default(),
        credits_released: true,
        drained: true,
    };
    let b = &summarize_telemetry(&outcome, 1.0).buckets[0];
    // n = 21: p95 is rank ceil(19.95) = 20 of the sorted finite-normalised values.
    assert_eq!(b.p95_task_ms.to_bits(), 9.0f64.to_bits());
    assert_eq!(b.max_task_ms.to_bits(), 9.0f64.to_bits());
}

#[test]
fn summarize_telemetry_retains_cuda_timings_from_failed_search_tasks() {
    let mut rec = TaskRecord::failed("f1", "search", "mid-chunk failure", Cache::Miss);
    rec.ligand_atoms = Some(12);
    rec.torsions = Some(1);
    rec.ligand_bucket = ligand_bucket_name(12, 1);
    rec.prepare_ms = 2.0;
    rec.grid_build_ms = 10.0;
    rec.search_ms = 15.0;
    rec.total_ms = 27.0;
    rec.total_evaluations = 42;
    rec.evaluations_complete = false;
    rec.cuda_timings = Some(CudaTaskTimings {
        kernel_ms: 9.5,
        htod_ms: 1.25,
        dtoh_ms: 0.75,
        grid_kernel_ms: 8.0,
    });
    let outcome = Outcome {
        records: vec![rec],
        assigned_devices: vec![Some(0)],
        stats: Stats::default(),
        credits_released: true,
        drained: true,
    };
    let t = summarize_telemetry(&outcome, 30.0);
    assert!((t.cuda_kernel_ms_total - 9.5).abs() < 1e-9);
    assert!((t.cuda_htod_ms_total - 1.25).abs() < 1e-9);
    assert!((t.cuda_dtoh_ms_total - 0.75).abs() < 1e-9);
    assert!((t.cuda_grid_kernel_ms_total - 8.0).abs() < 1e-9);
    assert_eq!(t.total_evaluations, 42);
    let cfg =
        parse_args(&["--manifest", "m", "--out-dir", "o", "--backend", "cuda"].map(str::to_owned))
            .unwrap();
    let input = r#"{"tasks":[{"task_id":"f1","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
    let tasks = parse_manifest(input, Path::new("."), &cfg).unwrap();
    let json = format_batch_json(&cfg, &tasks, &outcome, &t, 30.0);
    assert!(json.contains(r#""tasks_with_unknown_evaluations": 1"#));
    assert!(json.contains(r#""evaluations_complete": false"#));
}

#[test]
fn slow_preparation_during_resident_refill_waits_instead_of_stalling() {
    // A free slot does not mean try_recv delivered the next input.
    assert!(wait_for_resident_chunk(true, false, true, false, false));
    assert!(!wait_for_resident_chunk(true, false, true, false, true));
    assert!(!wait_for_resident_chunk(false, true, false, true, false));
    assert!(wait_for_resident_chunk(true, true, true, false, true));
    assert!(wait_for_resident_chunk(true, false, true, true, true));
}

#[test]
fn auto_output_worker_respects_available_cores_and_admission() {
    let base = ["--manifest", "m", "--out-dir", "o"];
    for (options, tasks, cores, expected) in [
        (&["--backend", "cuda", "--cpu-threads", "2"][..], 2, 2, true),
        (&["--backend", "cuda", "--cpu-threads", "1"], 2, 8, false),
        (&["--backend", "cuda", "--cpu-threads", "2"], 2, 1, false),
        (&["--backend", "cuda"], 1, 8, false),
        (&["--backend", "cuda", "--max-inflight", "1"], 2, 8, false),
        (&["--backend", "cuda", "--devices", "0,1"], 2, 8, false),
        (
            &["--backend", "cuda", "--cpu-threads", "2", "--prep-prefetch"],
            2,
            8,
            false,
        ),
        (&["--backend", "cpu", "--cpu-threads", "1"], 2, 8, false),
        (&["--output-worker"], 1, 1, true),
    ] {
        let args = base
            .iter()
            .chain(options)
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        let mut cfg = parse_args(&args).unwrap();
        cfg.configure_output_worker(tasks, cores);
        assert_eq!(cfg.output_worker, expected, "{options:?}");
    }
}

#[test]
fn two_output_workers_drain_with_identical_scientific_outputs() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let scratch = Scratch::new("fd-screen-parallel-writers");
    let root = &scratch.0;
    let rows = ["a", "b", "raced", "c"].map(|id| {
        format!(r#"{{"task_id":"{id}","ligand":"rigid_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#)
    }).join(",");
    let manifest = format!(r#"{{"tasks":[{rows}]}}"#);
    let runs = [("serial", false), ("parallel", true)].map(|(label, parallel)| {
        let out = root.join(label);
        fs::create_dir_all(out.join("tasks")).unwrap();
        let args = [
            "--manifest",
            "unused",
            "--out-dir",
            out.to_str().unwrap(),
            "--backend",
            "cpu",
            "--cpu-threads",
            "1",
            "--output-worker",
            "--max-inflight",
            "3",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "2",
            "--local-evals",
            "32",
            "--spacing",
            "1.0",
        ]
        .map(str::to_owned);
        let mut cfg = parse_args(&args).unwrap();
        cfg.parallel_output = parallel;
        let tasks = parse_manifest(&manifest, &fixtures, &cfg).unwrap();
        if parallel {
            fs::create_dir(out.join("tasks/raced")).unwrap();
            fs::write(out.join("tasks/raced/keep"), b"unrelated").unwrap();
        }
        let outcome = drive(&cfg, &tasks, None).unwrap();
        assert!(outcome.drained && outcome.credits_released);
        assert_eq!(
            outcome
                .records
                .iter()
                .map(|row| row.id.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "raced", "c"]
        );
        if parallel {
            assert_eq!(outcome.records[2].failure_kind, "write");
            assert_eq!(
                fs::read(out.join("tasks/raced/keep")).unwrap(),
                b"unrelated"
            );
            assert!(!out.join("tasks/raced/manifest.json").exists());
        }
        (out, outcome)
    });
    for index in [0, 1, 3] {
        let [(a_path, a_outcome), (b_path, b_outcome)] = &runs;
        let left = &a_outcome.records[index];
        let right = &b_outcome.records[index];
        assert_eq!(left.status, "completed", "{}", left.message);
        assert_eq!(right.status, "completed", "{}", right.message);
        assert_eq!(left.total_evaluations, right.total_evaluations);
        assert_eq!(left.best_score, right.best_score);
        let left_dir = a_path.join("tasks").join(&left.id);
        let right_dir = b_path.join("tasks").join(&right.id);
        let left_manifest = fs::read_to_string(left_dir.join("manifest.json")).unwrap();
        let right_manifest = fs::read_to_string(right_dir.join("manifest.json")).unwrap();
        for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
            let artifact = fs::read(left_dir.join(name)).unwrap();
            assert_eq!(artifact, fs::read(right_dir.join(name)).unwrap());
            let hash = fd_chem::sha256_hex(&artifact);
            assert!(left_manifest.contains(&hash));
            assert!(right_manifest.contains(&hash));
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn two_output_workers_require_a_fresh_legacy_cuda_task_root() {
    let scratch = Scratch::new("fd-screen-fresh-writers");
    let root = &scratch.0;
    let base = [
        "--manifest",
        "m",
        "--out-dir",
        root.to_str().unwrap(),
        "--backend",
        "cuda",
        "--cpu-threads",
        "3",
        "--output-worker",
    ];
    for options in [
        &["--resume"][..],
        &["--overwrite"],
        &["--device-ordinal", "0", "--prep-prefetch"],
        &["--refine-direct", "rescore"],
        &["--devices", "0,1"],
        &["--max-inflight", "1"],
    ] {
        let args = base
            .iter()
            .chain(options)
            .map(|value| value.to_string())
            .collect::<Vec<_>>();
        let mut cfg = parse_args(&args).unwrap();
        cfg.configure_parallel_output(3, 3);
        assert_eq!(cfg.output_worker_count(), 1, "{options:?}");
        assert!(!root.join("tasks").exists());
    }
    let mut cfg = parse_args(&base.map(str::to_owned)).unwrap();
    for cores in [1, 2] {
        cfg.configure_parallel_output(3, cores);
        assert_eq!(cfg.output_worker_count(), 1);
        assert!(!root.join("tasks").exists());
    }
    let mut two_thread_args = base.map(str::to_owned);
    two_thread_args[7] = "2".to_owned();
    let mut two_thread_cfg = parse_args(&two_thread_args).unwrap();
    two_thread_cfg.configure_parallel_output(3, 3);
    assert_eq!(two_thread_cfg.output_worker_count(), 1);
    assert!(!root.join("tasks").exists());
    cfg.configure_parallel_output(3, 3);
    assert_eq!(cfg.output_worker_count(), 2);
    fs::write(root.join("tasks/unrelated"), b"keep").unwrap();
    cfg.configure_parallel_output(3, 3);
    assert_eq!(cfg.output_worker_count(), 1);
    assert_eq!(fs::read(root.join("tasks/unrelated")).unwrap(), b"keep");
}

const PACKING_ARGS: [&str; 8] = [
    "--manifest",
    "m",
    "--out-dir",
    "o",
    "--backend",
    "cuda",
    "--exhaustiveness",
    "72",
];

/// The `u64` is the summed device bytes the prepared specs reserve.
fn packing_attempts(
    cfg: &ScreenArgs,
    names: &[&str],
) -> (BTreeMap<usize, Live>, Vec<TaskAttempt>, u64) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let rows = names.iter().enumerate().map(|(i, name)| {
        format!(r#"{{"task_id":"t{i}","seed":{i},"ligand":"{name}_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#)
    }).collect::<Vec<_>>().join(",");
    let tasks = parse_manifest(&format!("[{rows}]"), &fixtures, cfg).unwrap();
    let mut live = BTreeMap::new();
    let mut attempts = Vec::new();
    let mut reserved = 0;
    for (index, task) in tasks.iter().enumerate() {
        let (prepared, key, grid_bytes, spec) =
            prepare_one(index, task, false, 0, &mut Default::default())
                .unwrap()
                .0
                .unwrap();
        reserved += spec.work.device_bytes;
        live.insert(
            index,
            Live {
                ligand_atoms: prepared.ligand_atom_count(),
                torsions: prepared.torsion_count(),
                ligand_bucket: String::new(),
                prepared,
                key,
                grid_bytes,
            },
        );
        attempts.push(TaskAttempt {
            id: spec.id,
            attempt: fd_optim::streaming::AttemptId(0),
            rng_key: index as u64,
            budget: spec.budget,
        });
    }
    (live, attempts, reserved)
}

#[test]
fn auto_packing_dispatch_uses_real_batch_mapping_budget_and_shape() {
    let base = PACKING_ARGS.map(str::to_owned);
    let cfg = parse_args(&base).unwrap();
    let (mut live, attempts, reserved) = packing_attempts(&cfg, &["rigid", "one_torsion", "rigid"]);
    let group = |cfg: &ScreenArgs, attempts: &[TaskAttempt], budget| {
        cuda_batch_groups(
            cfg,
            attempts,
            &live,
            Some(DeviceLaunchProfile::default()),
            budget,
        )
        .into_iter()
        .map(|(ragged, rows)| (ragged, rows.len()))
        .collect::<Vec<_>>()
    };
    assert_eq!(group(&cfg, &attempts, reserved), [(true, 3)]);
    assert_eq!(group(&cfg, &attempts, 1), [(false, 2), (false, 1)]);
    assert_eq!(
        group(&cfg, &[attempts[0], attempts[2]], reserved),
        [(false, 2)]
    );
    assert_eq!(group(&cfg, &attempts[..1], reserved), [(false, 1)]);
    for options in [
        &["--cuda-mapping", "thread"][..],
        &["--cuda-mapping", "auto"],
        &["--optimizer", "opt01"],
        &["--resident-mc"],
        &["--devices", "0,1"],
    ] {
        let args = [
            base.to_vec(),
            options.iter().map(|s| s.to_string()).collect(),
        ]
        .concat();
        let explicit = parse_args(&args).unwrap();
        assert_eq!(
            group(&explicit, &attempts, reserved),
            [(false, 2), (false, 1)]
        );
    }
    // One member resolves to warp under its own small per-task chain count.
    live.get_mut(&1).unwrap().prepared.cfg.exhaustiveness = 1;
    assert!(cuda_batch_groups(
        &cfg,
        &attempts,
        &live,
        Some(DeviceLaunchProfile::default()),
        reserved
    )
    .iter()
    .all(|(ragged, _)| !ragged));
}

#[test]
fn auto_packing_keeps_one_mixed_subset_only_when_it_reduces_launches() {
    let cfg = parse_args(&PACKING_ARGS.map(str::to_owned)).unwrap();
    let profile = DeviceLaunchProfile::default();
    let plan = |live: &BTreeMap<usize, Live>, attempts: &[TaskAttempt], reserved| {
        let groups = cuda_batch_groups(&cfg, attempts, live, Some(profile), reserved);
        // Every attempt is dispatched exactly once.
        let mut ids: Vec<u64> = groups
            .iter()
            .flat_map(|(_, rows)| rows.iter().map(|a| a.id.0))
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..attempts.len() as u64).collect::<Vec<_>>());
        groups
            .into_iter()
            .map(|(ragged, rows)| (ragged, rows.iter().map(|a| a.id.0).collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    let bytes = |live: &BTreeMap<usize, Live>, i: usize| {
        ragged_task_bytes(&live[&i].prepared, profile).unwrap()
    };

    // Mixed: the middle task is ineligible (warp mapping), the rest pack.
    let (mut live, attempts, _) = packing_attempts(&cfg, &["rigid", "one_torsion", "two_torsion"]);
    live.get_mut(&1).unwrap().prepared.cfg.exhaustiveness = 1;
    let eligible = bytes(&live, 0) + bytes(&live, 2);
    assert_eq!(
        plan(&live, &attempts, eligible),
        [(true, vec![0, 2]), (false, vec![1])]
    );
    // Tight: the reservation fits only the first eligible task, so no
    // mixed subset forms and the legacy homogeneous groups remain.
    assert_eq!(
        plan(&live, &attempts, bytes(&live, 0)),
        [(false, vec![0]), (false, vec![1]), (false, vec![2])]
    );
    // Zero cap behaves like the legacy path.
    assert_eq!(
        plan(&live, &attempts, 0),
        [(false, vec![0]), (false, vec![1]), (false, vec![2])]
    );
    // Tail: input order wins and an oversize third task is skipped.
    let (live, attempts, _) = packing_attempts(&cfg, &["rigid", "one_torsion", "two_torsion"]);
    let two = bytes(&live, 0) + bytes(&live, 1);
    assert_eq!(
        plan(&live, &attempts, two),
        [(true, vec![0, 1]), (false, vec![2])]
    );
    // All compatible and everything fits: the existing single pack.
    let all = two + bytes(&live, 2);
    assert_eq!(plan(&live, &attempts, all), [(true, vec![0, 1, 2])]);
    // No launch reduction (two groups, subset leaves one): legacy groups.
    let (mut live, attempts, _) = packing_attempts(&cfg, &["rigid", "rigid", "one_torsion"]);
    live.get_mut(&2).unwrap().prepared.cfg.exhaustiveness = 1;
    assert_eq!(
        plan(&live, &attempts, bytes(&live, 0) * 2),
        [(false, vec![0, 1]), (false, vec![2])]
    );
}

#[test]
fn ragged_search_modes_preserve_the_requested_global_controller() {
    let args = [
        "--manifest",
        "m.json",
        "--out-dir",
        "out",
        "--backend",
        "cuda",
        "--ragged-mc",
    ];
    for (extra, resident) in [
        (
            &["--optimizer", "opt00", "--cuda-mapping", "thread"][..],
            false,
        ),
        (&["--resident-mc", "--optimizer", "opt00"], true),
        (
            &[
                "--resident-mc",
                "--optimizer",
                "opt01",
                "--cuda-mapping",
                "warp",
            ],
            true,
        ),
    ] {
        let values = args
            .iter()
            .chain(extra)
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        let parsed = parse_args(&values).unwrap();
        assert!(parsed.ragged_mc);
        assert_eq!(parsed.resident_mc, resident);
    }
}

#[test]
fn screen_wide_preset_is_opt_in_and_preserves_task_overrides() {
    let base = [
        "--manifest",
        "m.json",
        "--out-dir",
        "out",
        "--backend",
        "cuda",
    ];
    let parse = |extra: &[&str]| {
        parse_args(
            &base
                .iter()
                .chain(extra)
                .map(|s| (*s).to_owned())
                .collect::<Vec<_>>(),
        )
    };
    let legacy = parse(&["--resident-mc"]).unwrap();
    assert_eq!(legacy.exhaustiveness, 8);
    assert_eq!(legacy.preset, None);

    let wide = parse(&["--policy-preset", "resident-wide@1"]).unwrap();
    assert!(wide.resident_mc);
    assert_eq!(wide.exhaustiveness, 256);
    assert!(!wide.auto_optimizer);
    assert!(wide.preset_auto_exhaustiveness);
    assert_eq!(wide.mc_steps, BudgetValue::Auto);
    assert_eq!(wide.local_evals, BudgetValue::Auto);

    let text = r#"{"tasks":[
        {"task_id":"a","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}},
        {"task_id":"b","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]},"exhaustiveness":11,"mc_steps":7,"local_evals":40}
    ]}"#;
    let tasks = parse_manifest(text, Path::new("."), &wide).unwrap();
    assert_eq!(
        tasks[0].dock.opt_ins.auto_budget,
        crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
            auto_exhaustiveness: true,
        }
    );
    assert_eq!(tasks[1].dock.exhaustiveness, 11);
    assert_eq!(tasks[1].dock.mc_steps, BudgetValue::Explicit(7));
    assert_eq!(tasks[1].dock.local_evals, BudgetValue::Explicit(40));
    assert_eq!(
        tasks[1].dock.opt_ins.auto_budget,
        crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
            auto_exhaustiveness: false,
        }
    );
    assert!(parse(&[
        "--policy-preset",
        "resident-wide@1",
        "--search-strategy",
        "csa"
    ])
    .is_err());
    let cpu = [
        "--manifest",
        "m.json",
        "--out-dir",
        "out",
        "--policy-preset",
        "resident-wide@1",
    ];
    assert!(parse_args(&cpu.map(str::to_owned)).is_err());
}

#[test]
fn static_shards_borrow_tasks_and_apply_the_worker_device_at_preparation() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let args = [
        "--manifest",
        "m.json",
        "--out-dir",
        "out",
        "--backend",
        "cuda",
    ]
    .into_iter()
    .chain(["--devices", "7,3"])
    .map(str::to_owned)
    .collect::<Vec<_>>();
    let cfg = parse_args(&args).unwrap();
    // Equal-cost pairs make the longest-work-first shards [0, 2] and [1, 3].
    let rows = [(0, 64), (1, 64), (2, 1), (3, 1)].map(|(i, exhaustiveness)| {
        format!(r#"{{"task_id":"t{i}","seed":{},"exhaustiveness":{exhaustiveness},"ligand":"rigid_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#, 100 + i)
    });
    let tasks = parse_manifest(&format!("[{}]", rows.join(",")), &fixtures, &cfg).unwrap();
    let shards = partition_indices(&tasks, cfg.devices.len());
    assert_eq!(shards, vec![vec![0, 2], vec![1, 3]]);
    let source = tasks[0].dock.device_ordinal;
    for (&ordinal, indices) in cfg.devices.iter().zip(&shards) {
        let view = TaskView {
            tasks: &tasks,
            shard: Some(indices),
        };
        assert!(std::ptr::eq(&view[1], &tasks[indices[1]]));
        let rows: Vec<_> = view.iter().map(|t| (t.id.as_str(), t.dock.seed)).collect();
        let expected: Vec<_> = indices
            .iter()
            .map(|&i| (tasks[i].id.as_str(), 100 + i as u64))
            .collect();
        assert_eq!(rows, expected);
        for (position, &index) in indices.iter().enumerate() {
            let (prepared, ..) = prepare_checked(
                position,
                &view[position],
                false,
                ordinal,
                &mut Default::default(),
            )
            .unwrap()
            .0
            .unwrap();
            assert_eq!(prepared.cfg.device_ordinal, ordinal);
            assert_eq!(prepared.cfg.seed, 100 + index as u64);
        }
    }
    assert!(tasks.iter().all(|t| t.dock.device_ordinal == source));
}

fn prepared_wide_tasks(extra: &[&str], overrides: &str) -> (ScreenArgs, Vec<TaskDef>) {
    let args = [
        "--manifest",
        "m.json",
        "--out-dir",
        "out",
        "--backend",
        "cuda",
    ];
    let cfg = parse_args(
        &args
            .iter()
            .chain(extra)
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let text = format!(
        r#"{{"tasks":[{{"task_id":"a","receptor":"receptor.fdmol","ligand":"ligand.fdmol","box":{{"center":[0,0,0],"size":[9,9,9]}}{overrides}}}]}}"#
    );
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    let tasks = parse_manifest(&text, &base, &cfg).unwrap();
    (cfg, tasks)
}

#[test]
fn only_ordered_screen_tasks_request_pair_staging() {
    for (extra, staged) in [
        (&[][..], false),
        (&["--resident-mc"], false),
        (&["--resident-mc", "--optimizer", "opt00"], false),
        (&["--resident-mc", "--optimizer", "opt01"], false),
        (&["--resident-mc", "--ragged-mc"], false),
        (
            &[
                "--resident-mc",
                "--ragged-mc",
                "--optimizer",
                "opt00",
                "--ordered-pair-gradients",
            ],
            false,
        ),
        (
            &[
                "--resident-mc",
                "--optimizer",
                "opt00",
                "--ordered-pair-gradients",
            ],
            true,
        ),
    ] {
        let (_, tasks) = prepared_wide_tasks(extra, "");
        assert_eq!(
            tasks[0].dock.opt_ins.resident_workspace_trial.is_ordered(),
            staged,
            "{extra:?}"
        );
    }
}

#[test]
fn resident_wide_opt00_boundary() {
    // 250 torsions are 256 DOF, the dense BFGS limit.
    let resolve = |extra: &[&str], torsions| {
        let (_, tasks) = prepared_wide_tasks(extra, "");
        tasks[0].dock.optimizer_for_ligand(torsions)
    };
    const WIDE: [&str; 2] = ["--policy-preset", "resident-wide@1"];
    let with = |optimizer| [WIDE[0], WIDE[1], "--optimizer", optimizer];

    assert_eq!(resolve(&WIDE, 250).unwrap(), OptimizerVariant::Opt00Bfgs);
    let (code, message) = resolve(&WIDE, 251).unwrap_err();
    assert_eq!(code, 2);
    assert!(message.contains("ligand DOF 257"), "{message}");
    assert!(message.contains("--optimizer opt01"), "{message}");
    assert!(!message.contains("opt02"), "{message}");
    assert!(!message.contains("opt03"), "{message}");

    for torsions in [250, 251] {
        assert_eq!(
            resolve(&with("opt01"), torsions).unwrap(),
            OptimizerVariant::Opt01Lbfgs
        );
    }
    assert_eq!(
        resolve(&with("opt00"), 250).unwrap(),
        OptimizerVariant::Opt00Bfgs
    );
    assert!(resolve(&with("opt00"), 251).is_err());
    let (_, message) = resolve(&with("opt00"), 251).unwrap_err();
    assert!(!message.contains("opt02"), "{message}");
    assert!(!message.contains("opt03"), "{message}");

    for control in [
        &[][..],
        &["--resident-mc"],
        &["--policy-preset", "legacy@1"],
    ] {
        assert_eq!(
            resolve(control, 250).unwrap(),
            OptimizerVariant::Opt00Bfgs,
            "{control:?}"
        );
        assert_eq!(
            resolve(control, 251).unwrap(),
            OptimizerVariant::Opt01Lbfgs,
            "{control:?}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn resident_wide_replay_identity() {
    let digest = |global: &[&str], overrides: &str| {
        let mut extra = vec!["--policy-preset", "resident-wide@1"];
        extra.extend_from_slice(global);
        let (cfg, mut tasks) = prepared_wide_tasks(&extra, overrides);
        screen_journal::plan(&cfg, &mut tasks).unwrap().digest
    };
    let global = ["--exhaustiveness", "256"];
    let task = r#","exhaustiveness":256"#;
    let auto = digest(&[], "");
    let dynamic = digest(&["--dynamic-slots"], "");
    let pooled = digest(&["--reuse-workspaces"], "");
    let both = digest(&["--dynamic-slots", "--reuse-workspaces"], "");
    let stream16 = digest(&["--max-inflight", "128", "--resident-streams", "16"], "");
    let stream128 = digest(&["--max-inflight", "128", "--resident-streams", "128"], "");
    let policies = [auto, dynamic, pooled, both, stream16, stream128];
    for (i, policy) in policies.iter().enumerate() {
        assert!(!policies[..i].contains(policy));
    }
    let explicit_global = digest(&global, "");
    let explicit_task = digest(&[], task);

    assert_ne!(auto, explicit_global);
    assert_ne!(auto, explicit_task);
    // Same effective task policy, whichever level spelled it.
    assert_eq!(explicit_global, explicit_task);
    assert_eq!(auto, digest(&[], ""));
    assert_eq!(explicit_global, digest(&global, ""));
}

#[test]
fn continuous_tail_excludes_live_tasks_still_waiting_for_a_slot_or_grid() {
    assert!(!resident_queue_drained(5, 2, 2));
    assert!(!resident_queue_drained(3, 0, 2));
    assert!(resident_queue_drained(5, 3, 2));
    assert!(resident_queue_drained(2, 0, 2));
    assert!(resident_queue_drained(0, 0, 0));
}

#[test]
fn continuous_workspace_budget_uses_post_dispatch_grid_residency() {
    let mut grids = BTreeMap::from([("idle".into(), 40), ("pinned".into(), 30)]);
    assert_eq!(release_dispatch_grids(&mut grids, &[], 100), 30);
    // This ticket needs 50 bytes, so dispatch has already evicted the idle grid.
    let bytes = release_dispatch_grids(&mut grids, &["idle".into()], 100);
    assert_eq!(bytes, 70);
    assert_eq!(grids, BTreeMap::from([("pinned".into(), 30)]));
    assert_eq!(release_dispatch_grids(&mut grids, &[], 100), 70);
}

#[test]
fn continuous_oom_holds_new_dispatch_until_deferred_ticket_is_settled() {
    assert!(can_dispatch_resident(2, false, 8));
    let mut deferred = Some((2, String::from("ticket-17")));
    for active in [2, 1, 0] {
        assert!(!can_dispatch_resident(active, deferred.is_some(), 8));
    }
    // More chunks on the same active slots cannot relieve allocation pressure.
    for _ in 0..4 {
        assert_eq!(take_oom_retry(&mut deferred, 2), None);
    }
    let ticket = take_oom_retry(&mut deferred, 1).unwrap();
    assert_eq!(ticket, "ticket-17");
    deferred = Some((1, ticket));
    assert_eq!(take_oom_retry(&mut deferred, 1), None);
    assert_eq!(
        take_oom_retry(&mut deferred, 0).as_deref(),
        Some("ticket-17")
    );
    assert_eq!(take_oom_retry(&mut deferred, 0), None);
    assert!(can_dispatch_resident(1, deferred.is_some(), 8));
    assert!(!can_dispatch_resident(8, false, 8));
}

#[test]
fn staged_opt00_workspace_has_distinct_replay_identity_and_header_only_when_enabled() {
    let mut keys = std::collections::HashSet::new();
    let base_ordered = [
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
    ];
    let staged_args = [
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
        "--staged-opt00-workspace",
    ];
    for (extra, expect_staged) in [
        (&["--resident-mc", "--optimizer", "opt00"][..], false),
        (&base_ordered[..], false),
        (&staged_args[..], true),
    ] {
        let (cfg, mut tasks) = prepared_wide_tasks(extra, "");
        assert_eq!(
            tasks[0]
                .dock
                .opt_ins
                .resident_workspace_trial
                .is_staged_opt00(),
            expect_staged
        );
        assert_eq!(
            tasks[0].dock.opt_ins.resident_workspace_trial.is_ordered(),
            extra.contains(&"--ordered-pair-gradients")
        );
        assert!(keys.insert(screen_journal::plan(&cfg, &mut tasks).unwrap().digest));
        let outcome = Outcome {
            records: vec![TaskRecord::failed(
                "task-0",
                "search",
                "failed",
                Cache::Miss,
            )],
            assigned_devices: vec![Some(0)],
            stats: Stats::default(),
            credits_released: true,
            drained: true,
        };
        let telemetry = summarize_telemetry(&outcome, 1.0);
        let report = format_batch_json(&cfg, &tasks, &outcome, &telemetry, 1.0);
        parse_json(&report).unwrap();
        if expect_staged {
            assert!(report.contains(r#""ordered_pair_gradients": true"#));
            assert!(report.contains(r#""staged_opt00_workspace": true"#));
            assert!(
                report.contains(r#""cuda_mapping": "ordered-pair-staged-opt00-warp4-per-chain""#)
            );
        } else {
            assert!(!report.contains("staged_opt00_workspace"));
        }
    }
}

#[test]
fn staged_opt00_workspace_validates_explicit_continuous_vina_opt00() {
    let parse = |extra: &[&str]| {
        let mut args = vec!["--manifest", "m", "--out-dir", "out"];
        args.extend_from_slice(extra);
        parse_args(&args.into_iter().map(str::to_owned).collect::<Vec<_>>())
    };
    let valid = [
        "--backend",
        "cuda",
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
        "--staged-opt00-workspace",
    ];
    let parsed = parse(&valid).unwrap();
    assert!(parsed.trial.is_staged_opt00());
    assert!(parsed.resident_mc && !parsed.ragged_mc);
    assert_eq!(parsed.scoring, ScoringKind::Vina);

    // Explicit Vina and compatible pool/stream controls remain accepted.
    assert!(parse(&[&valid[..], &["--scoring", "vina", "--reuse-workspaces"]].concat()).is_ok());
    assert!(parse(&[&valid[..], &["--preset", "resident-wide@1"]].concat()).is_ok());

    // Duplicate flag rejected.
    let dup = parse(&[&valid[..], &["--staged-opt00-workspace"]].concat())
        .err()
        .unwrap();
    assert!(dup.1.contains("duplicate option"), "{}", dup.1);

    // Missing explicit --resident-mc (even when implied by preset or halton),
    // missing --ordered-pair-gradients, missing explicit --optimizer opt00,
    // non-Vina, ragged, non-MC, CPU, and opt01 routes are rejected.
    for invalid in [
        &[
            "--backend",
            "cpu",
            "--optimizer",
            "opt00",
            "--staged-opt00-workspace",
        ][..],
        &[
            "--backend",
            "cuda",
            "--preset",
            "resident-wide@1",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--preset",
            "resident-dof-v2",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--init-sampler",
            "halton",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt01",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--ragged-mc",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--scoring",
            "vinardo",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--search-strategy",
            "lga",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--ordered-pair-gradients",
            "--cuda-mapping",
            "thread",
            "--staged-opt00-workspace",
        ],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt01",
            "--opt01-trial",
            "3",
            "--staged-opt00-workspace",
        ],
    ] {
        let err = parse(invalid).err().unwrap();
        assert_eq!(err.0, 2, "{invalid:?}: {}", err.1);
    }
}

#[test]
fn ordered_ragged_is_a_distinct_replay_policy_without_pair_staging() {
    let mut keys = std::collections::HashSet::new();
    for ragged in [false, true] {
        for ordered in [false, true] {
            let mut args = vec!["--resident-mc", "--optimizer", "opt00"];
            if ragged {
                args.push("--ragged-mc");
            }
            if ordered {
                args.push("--ordered-pair-gradients");
            }
            let (cfg, mut tasks) = prepared_wide_tasks(&args, "");
            assert_eq!(tasks[0].dock.opt_ins.ragged_ordered, ordered && ragged);
            assert_eq!(
                tasks[0].dock.opt_ins.resident_workspace_trial.is_ordered(),
                ordered && !ragged
            );
            assert!(keys.insert(screen_journal::plan(&cfg, &mut tasks).unwrap().digest));
        }
    }
}

#[test]
fn opt01_trials_have_distinct_replay_identities() {
    let mut keys = std::collections::HashSet::new();
    for trial in [
        None,
        Some("1"),
        Some("3"),
        Some("5"),
        Some("7"),
        Some("normalized-1"),
        Some("normalized-3"),
        Some("normalized-5"),
        Some("normalized-7"),
        Some("rechart-7"),
        Some("rechart-normalized-7"),
    ] {
        let mut args = vec!["--resident-mc", "--optimizer", "opt01"];
        if let Some(value) = trial {
            args.extend(["--opt01-trial", value]);
        }
        let (cfg, mut tasks) = prepared_wide_tasks(&args, "");
        assert!(keys.insert(screen_journal::plan(&cfg, &mut tasks).unwrap().digest));
    }
}

#[test]
fn resident_stream_limits_are_explicit_and_bounded() {
    let parse = |width: &str, window: &str, extra: &[&str]| {
        let mut args = vec![
            "--manifest",
            "m",
            "--out-dir",
            "out",
            "--resident-streams",
            width,
            "--max-inflight",
            window,
        ];
        args.extend_from_slice(extra);
        parse_args(&args.into_iter().map(str::to_owned).collect::<Vec<_>>())
    };
    let cuda = ["--backend", "cuda", "--resident-mc"];
    for n in [16, 32, 64, 128] {
        let cfg = parse(&n.to_string(), "128", &cuda).unwrap();
        assert_eq!(cfg.resident_streams, Some(n));
        let pool = crate::dock::ResidentPool {
            stream_limit: cfg.resident_streams,
            dynamic: true,
            ..Default::default()
        };
        assert_eq!(pool.staging_limit(), 2 * n);
    }
    assert_eq!(crate::dock::ResidentPool::default().staging_limit(), 16);
    for bad in ["0", "17", "129", "256"] {
        assert!(parse(bad, "256", &cuda).is_err());
    }
    assert!(parse("32", "16", &cuda).is_err());
    assert!(parse("16", "16", &[]).is_err());
    assert!(parse("16", "16", &["--backend", "cuda"]).is_err());
    assert!(parse(
        "16",
        "16",
        &["--backend", "cuda", "--resident-mc", "--ragged-mc"]
    )
    .is_err());
}

#[test]
fn screen_parses_and_propagates_cuda_mapping() {
    let args = parse_args(&[
        "--manifest".into(),
        "m.json".into(),
        "--out-dir".into(),
        "out".into(),
        "--backend".into(),
        "cuda".into(),
        "--cuda-mapping".into(),
        "warp".into(),
    ])
    .unwrap();
    assert_eq!(args.cuda_mapping, CudaMappingKind::Warp);
    let text = r#"{"tasks":[{"task_id":"a","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
    let tasks = parse_manifest(text, Path::new("."), &args).unwrap();
    assert_eq!(tasks[0].dock.cuda_mapping, CudaMappingKind::Warp);

    let base = ["--manifest", "m.json", "--out-dir", "out"];
    for mapping in ["auto", "thread", "warp", "block"] {
        let cpu = [base.as_slice(), &["--cuda-mapping", mapping]].concat();
        let args = cpu.into_iter().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(
            parse_args(&args).err().unwrap(),
            usage_err("--cuda-mapping applies only to --backend cuda")
        );
    }

    for bad in [
        vec![
            "--backend",
            "cuda",
            "--optimizer",
            "opt03",
            "--cuda-mapping",
            "warp",
        ],
        vec!["--backend", "cuda", "--cuda-mapping", "unknown"],
        vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--cuda-mapping",
            "thread",
        ],
        vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--search-strategy",
            "lga",
        ],
        vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--search-strategy",
            "csa",
        ],
        vec!["--search-strategy", "bad"],
        vec!["--rmsd-metric", "bad"],
    ] {
        let mut full = base.map(str::to_owned).to_vec();
        full.extend(bad.into_iter().map(str::to_owned));
        assert_eq!(parse_args(&full).err().map(|e| e.0), Some(2));
    }

    let strat_args = parse_args(&[
        "--manifest".into(),
        "m.json".into(),
        "--out-dir".into(),
        "out".into(),
        "--search-strategy".into(),
        "lga".into(),
        "--rmsd-metric".into(),
        "symmetry".into(),
    ])
    .unwrap();
    assert_eq!(strat_args.search_strategy, SearchStrategyKind::Lga);
    assert_eq!(strat_args.rmsd_metric, RmsdMetricKind::Symmetry);
}

/// Direct refinement runs, then publication fails: the task record keeps
/// the refinement work in its own columns and `write_ms` excludes it.
#[test]
fn publication_failure_after_refinement_keeps_refinement_accounting() {
    use crate::dock::{BudgetValue, CudaMappingKind, RmsdMetricKind};
    use crate::dock::{ScoringKind, SearchStrategyKind};
    use fd_optim::streaming::{AttemptId, ScientificBudget, TaskAttempt};

    let root = format!(
        "{}/../../fixtures/pdb_complexes/1stp",
        env!("CARGO_MANIFEST_DIR")
    );
    let scratch = Scratch::new("fd-screen-refine-fail");
    let scratch = &scratch.0;
    // A file where the task directory's parent should be makes every
    // artifact write fail, after the refinement stage has already run.
    let blocker = scratch.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let cfg = DockArgs {
        receptor_path: format!("{root}/receptor.fdmol"),
        ligand_path: format!("{root}/ligand.fdmol"),
        out_dir: blocker.join("task").to_string_lossy().into_owned(),
        box_spec: BoxSpec::JsonFile(format!("{root}/box.json")),
        backend: BackendKind::Cpu,
        cuda_mapping: CudaMappingKind::Auto,
        resident_mc: false,
        search_strategy: SearchStrategyKind::Mc,
        rmsd_metric: RmsdMetricKind::Direct,
        device_ordinal: 0,
        seed: 5,
        exhaustiveness: 2,
        num_modes: 3,
        mc_steps: BudgetValue::Explicit(3),
        local_evals: BudgetValue::Explicit(32),
        cpu_budget: CpuThreadBudget {
            threads: 1,
            source: fd_scoring::CpuThreadSource::Explicit,
        },
        optimizer: OptimizerVariant::Opt00Bfgs,
        auto_optimizer: false,
        scoring: ScoringKind::Vina,
        spacing: 1.0,
        overwrite: true,
        opt_ins: SearchOptIns::default(),
    };
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let run = prepared.search(&grid, None, grid.charge).unwrap();
    let job = WriteJob {
        database: None,
        parquet: None,
        attempt: TaskAttempt {
            id: TaskId(0),
            attempt: AttemptId(0),
            rng_key: 0,
            budget: ScientificBudget {
                chains: 2,
                search_steps: 3,
                max_evaluations: 32,
                retained_candidates: 3,
            },
        },
        id: "a".to_owned(),
        prepared,
        run,
        cache: Cache::None,
        grid_nodes: grid.nodes(),
        backend: BackendKind::Cpu,
        ligand_atoms: 19,
        torsions: 6,
        ligand_bucket: ligand_bucket_name(19, 6),
        refine_direct: RefineDirectMode::Rescore,
        refine_selection: None,
        profile_submitted: Some(Instant::now()),
        claim_output_dir: false,
    };
    let ack = finish_job(job).unwrap();
    let profile = ack.profile.unwrap();
    assert!(profile.grid_pose_records.is_none());
    assert!(profile.artifact_format.is_some());
    assert!(profile.artifact_publish_hash.is_some());
    assert!(profile.run_manifest.is_none());
    assert!(ack.profile_queue.is_some());
    assert!(ack.profile_finished.is_some());
    assert_eq!(ack.record.status, "failed");
    assert_eq!(ack.record.failure_kind, "write");
    assert!(ack.record.direct_refine_evaluations > 0);
    assert!(ack.record.refine_direct_ms > 0.0);
    let phases = ack.record.prepare_ms + ack.record.grid_build_ms + ack.record.search_ms;
    assert_eq!(ack.record.empirical_ms, 0.0);
    assert_eq!(ack.record.empirical_evaluations, 0);
    let expected_total = phases + ack.record.refine_direct_ms + ack.record.write_ms;
    assert!((ack.record.total_ms - expected_total).abs() < 1e-6);
    // `write_ms` is the finish time left after refinement, never negative.
    assert!(ack.record.write_ms >= 0.0);
}

/// Direct refinement and the empirical stage run, then publication fails:
/// the record keeps each stage in its own columns, `write_ms` excludes both,
/// and the phase total includes the empirical time.
#[test]
fn publication_failure_after_empirical_stage_keeps_empirical_accounting() {
    use crate::dock::{BudgetValue, CudaMappingKind, RmsdMetricKind};
    use crate::dock::{ScoringKind, SearchStrategyKind};
    use fd_optim::streaming::{AttemptId, ScientificBudget, TaskAttempt};

    let root = format!(
        "{}/../../fixtures/pdb_complexes/1stp",
        env!("CARGO_MANIFEST_DIR")
    );
    let scratch = Scratch::new("fd-screen-empirical-fail");
    let scratch = &scratch.0;
    // A file where the task directory's parent should be makes every
    // artifact write fail, after the refinement stage has already run.
    let blocker = scratch.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let cfg = DockArgs {
        receptor_path: format!("{root}/receptor.fdmol"),
        ligand_path: format!("{root}/ligand.fdmol"),
        out_dir: blocker.join("task").to_string_lossy().into_owned(),
        box_spec: BoxSpec::JsonFile(format!("{root}/box.json")),
        backend: BackendKind::Cpu,
        cuda_mapping: CudaMappingKind::Auto,
        resident_mc: false,
        search_strategy: SearchStrategyKind::Mc,
        rmsd_metric: RmsdMetricKind::Direct,
        device_ordinal: 0,
        seed: 5,
        exhaustiveness: 2,
        num_modes: 3,
        mc_steps: BudgetValue::Explicit(3),
        local_evals: BudgetValue::Explicit(32),
        cpu_budget: CpuThreadBudget {
            threads: 1,
            source: fd_scoring::CpuThreadSource::Explicit,
        },
        optimizer: OptimizerVariant::Opt00Bfgs,
        auto_optimizer: false,
        scoring: ScoringKind::Vina,
        spacing: 1.0,
        overwrite: true,
        opt_ins: SearchOptIns {
            pose_ranking: crate::dock::PoseRankingMode::EmpiricalCoreV2Refine,
            ..SearchOptIns::default()
        },
    };
    let prepared = PreparedDock::prepare(&cfg).unwrap();
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let run = prepared.search(&grid, None, grid.charge).unwrap();
    let job = WriteJob {
        database: None,
        parquet: None,
        attempt: TaskAttempt {
            id: TaskId(0),
            attempt: AttemptId(0),
            rng_key: 0,
            budget: ScientificBudget {
                chains: 2,
                search_steps: 3,
                max_evaluations: 32,
                retained_candidates: 3,
            },
        },
        id: "a".to_owned(),
        prepared,
        run,
        cache: Cache::None,
        grid_nodes: grid.nodes(),
        backend: BackendKind::Cpu,
        ligand_atoms: 19,
        torsions: 6,
        ligand_bucket: ligand_bucket_name(19, 6),
        refine_direct: RefineDirectMode::Rescore,
        refine_selection: None,
        profile_submitted: Some(Instant::now()),
        claim_output_dir: false,
    };
    let ack = finish_job(job).unwrap();
    let profile = ack.profile.unwrap();
    assert!(profile.grid_pose_records.is_none());
    assert!(profile.artifact_format.is_some());
    assert!(profile.artifact_publish_hash.is_some());
    assert!(profile.run_manifest.is_none());
    assert!(ack.profile_queue.is_some());
    assert!(ack.profile_finished.is_some());
    assert_eq!(ack.record.status, "failed");
    assert_eq!(ack.record.failure_kind, "write");
    assert!(ack.record.direct_refine_evaluations > 0);
    assert!(ack.record.refine_direct_ms > 0.0);
    assert!(ack.record.empirical_ms > 0.0);
    assert!(ack.record.empirical_evaluations > 0);
    let phases = ack.record.prepare_ms + ack.record.grid_build_ms + ack.record.search_ms;
    let expected_total =
        phases + ack.record.refine_direct_ms + ack.record.empirical_ms + ack.record.write_ms;
    assert!((ack.record.total_ms - expected_total).abs() < 1e-6);
    // `write_ms` is the finish time left after refinement, never negative.
    assert!(ack.record.write_ms >= 0.0);
}

#[test]
fn preview_preflight_skips_box_identity() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    let rec = fixture
        .join("receptor.fdmol")
        .to_string_lossy()
        .into_owned();
    let lig = fixture.join("ligand.fdmol").to_string_lossy().into_owned();
    let valid_box = fixture.join("box.json").to_string_lossy().into_owned();
    let missing_box = fixture
        .join("missing-box-for-preflight-test.json")
        .to_string_lossy()
        .into_owned();
    assert!(!Path::new(&missing_box).exists());

    let cfg = parse_args(
        &[
            "--manifest",
            "unused",
            "--out-dir",
            "unused",
            "--refine-direct",
            "rescore",
        ]
        .map(str::to_owned),
    )
    .unwrap();
    let manifest = format!(
        r#"{{"tasks":[
            {{"task_id":"ok","receptor":"{rec}","ligand":"{lig}","box_json":"{valid_box}"}},
            {{"task_id":"missing","receptor":"{rec}","ligand":"{lig}","box_json":"{missing_box}"}}
        ]}}"#
    );
    let tasks = parse_manifest(&manifest, Path::new("."), &cfg).unwrap();

    let preview = parquet_preflight(&tasks, false).unwrap();
    assert!(preview.boxes.is_empty());

    let canonical = parquet_preflight(&tasks, true).unwrap();
    assert_eq!(preview.prepared, canonical.prepared);
    assert_eq!(canonical.boxes.len(), 2);
    let expected_box = result_dataset::screen::json_box_identity(&valid_box);
    assert!(expected_box.is_some());
    assert_eq!(canonical.boxes.get(&valid_box), Some(&expected_box));
    assert_eq!(canonical.boxes.get(&missing_box), Some(&None));

    let over_max = vec![tasks[0].clone(); parquet::MAX_TASKS + 1];
    assert!(parquet_preflight(&over_max, false).is_err());

    let mut missing_only = tasks[1].clone();
    missing_only.ordinal = 0;
    let outcome = drive(&cfg, &[missing_only], None).unwrap();
    assert_eq!(outcome.records.len(), 1);
    assert_eq!(outcome.records[0].status, "failed");
    assert_eq!(outcome.records[0].failure_kind, "preparation");
}

/// A packed two-row library screened against one receptor with a box file.
struct PinFixture {
    scratch: Scratch,
    cfg: ScreenArgs,
    text: String,
}

impl PinFixture {
    fn new(name: &str) -> Self {
        let scratch = Scratch::new(name);
        let dir = scratch.0.clone();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        for stem in ["rigid_ligand", "two_torsion_ligand"] {
            for ext in ["fdmol", "pdbqt"] {
                let file = format!("{stem}.{ext}");
                fs::copy(fixtures.join(&file), dir.join(&file)).unwrap();
            }
        }
        for file in ["receptor.fdmol", "receptor.pdbqt", "box.json"] {
            fs::copy(
                fixtures.join("pdb_complexes/3ptb").join(file),
                dir.join(file),
            )
            .unwrap();
        }
        fs::write(
            dir.join("list"),
            "rigid_ligand.fdmol\ntwo_torsion_ligand.fdmol\n",
        )
        .unwrap();
        let path = |name: &str| dir.join(name).display().to_string();
        crate::prepared_library::run(&[
            "build".into(),
            "--fdmol-list".into(),
            path("list"),
            "--out".into(),
            path("pack"),
        ])
        .unwrap();
        let mut cfg = parse_args(&[
            "--manifest".into(),
            "m.json".into(),
            "--out-dir".into(),
            path("out"),
            "--ligand-library".into(),
            path("pack"),
        ])
        .unwrap();
        cfg.backend = BackendKind::Cpu;
        let row = |i: usize| {
            format!(
                r#"{{"task_id":"t{i}","receptor":"receptor.fdmol","ligand_row":{i},"box_json":"box.json"}}"#
            )
        };
        let text = format!("[{},{}]", row(0), row(1));
        Self { scratch, cfg, text }
    }

    fn tasks(&self) -> Vec<TaskDef> {
        parse_manifest(&self.text, &self.scratch.0, &self.cfg).unwrap()
    }

    fn pinned(&self) -> Vec<TaskDef> {
        let mut tasks = self.tasks();
        screen_journal::plan_with(&self.cfg, &mut tasks, true).unwrap();
        tasks
    }

    fn append(&self, name: &str) {
        let path = self.scratch.0.join(name);
        let mut bytes = fs::read(&path).unwrap();
        bytes.push(b'\n');
        fs::write(path, bytes).unwrap();
    }
}

fn pin_of(path: &Path) -> fd_chem::molecule::PinnedFile {
    let bytes = fs::read(path).unwrap();
    fd_chem::molecule::PinnedFile {
        len: bytes.len() as u64,
        sha256: *fd_optim::cache::sha256(&bytes).as_bytes(),
    }
}

#[test]
fn input_pins_are_opt_in_and_leave_the_journal_identity_unchanged() {
    let fixture = PinFixture::new("fd-screen-pin-plan");
    let dir = fixture.scratch.0.as_path();
    let cfg = &fixture.cfg;
    let mut default = fixture.tasks();
    let default_plan = screen_journal::plan(cfg, &mut default).unwrap();
    assert!(default.iter().all(|task| task.pins.is_none()));
    let mut pinned = fixture.tasks();
    let plan = screen_journal::plan_with(cfg, &mut pinned, true).unwrap();
    assert_eq!(plan.digest, default_plan.digest);
    let expected = InputPins {
        receptor: fd_chem::molecule::PinnedPreparedFiles {
            manifest: pin_of(&dir.join("receptor.fdmol")),
            pdbqt: pin_of(&dir.join("receptor.pdbqt")),
        },
        box_file: Some(pin_of(&dir.join("box.json"))),
    };
    for (a, b) in pinned.iter().zip(&default) {
        assert_eq!(a.pins, Some(expected));
        assert_eq!(a.input_identity, b.input_identity);
    }
    let (shard, own) = screen_journal::plan_shard_with(cfg, &fixture.text, dir, 2, true).unwrap();
    assert_eq!(shard.digest, plan.digest);
    assert_eq!(own.len(), 2);
    assert!(own.iter().all(|task| task.pins == Some(expected)));

    // A second receptor path, or ligands outside a library, pin nothing.
    fs::copy(dir.join("receptor.fdmol"), dir.join("other.fdmol")).unwrap();
    let two_receptors = fixture.text.replace(
        r#""receptor.fdmol","ligand_row":1"#,
        r#""other.fdmol","ligand_row":1"#,
    );
    let unpacked = fixture
        .text
        .replace(r#""ligand_row":0"#, r#""ligand":"rigid_ligand.fdmol""#)
        .replace(r#""ligand_row":1"#, r#""ligand":"rigid_ligand.fdmol""#);
    let mut no_library = cfg.clone();
    no_library.library = None;
    for (cfg, text) in [(cfg, two_receptors), (&no_library, unpacked)] {
        assert_ne!(text, fixture.text);
        let mut tasks = parse_manifest(&text, dir, cfg).unwrap();
        screen_journal::plan_with(cfg, &mut tasks, true).unwrap();
        assert!(tasks.iter().all(|task| task.pins.is_none()));
        let (_, own) = screen_journal::plan_shard_with(cfg, &text, dir, 2, true).unwrap();
        assert!(own.iter().all(|task| task.pins.is_none()));
    }
}

#[test]
fn pinned_preparation_aborts_on_changed_inputs_even_with_a_warm_cache() {
    for name in ["receptor.fdmol", "receptor.pdbqt", "box.json"] {
        for remove in [false, true] {
            let fixture = PinFixture::new("fd-screen-pin-change");
            let tasks = fixture.pinned();
            let mut reuse = screen_journal::InputReuse::default();
            // The prepared task keeps the parsed receptor alive in the cache.
            let (warm, _) = prepare_checked(0, &tasks[0], false, 0, &mut reuse).unwrap();
            let warm = warm.expect("pinned preparation");
            if remove {
                fs::remove_file(fixture.scratch.0.join(name)).unwrap();
            } else {
                fixture.append(name);
            }
            // The loader itself, without the surrounding identity checks.
            let (code, message) = prepare_one(1, &tasks[1], false, 0, &mut reuse)
                .err()
                .expect("changed input must abort, not reject the task");
            assert_eq!(code, exec_err("").0, "{message}");
            assert!(message.contains("task t1: pinned input"), "{message}");
            assert!(screen_journal::verify_inputs(&tasks[1], &mut reuse).is_err());
            drop(warm);
        }
    }
}

#[test]
fn pinned_verification_bounds_reads_and_keeps_invalid_inputs_ordinary() {
    for name in ["receptor.fdmol", "receptor.pdbqt", "box.json"] {
        let fixture = PinFixture::new("fd-screen-pin-bound");
        let tasks = fixture.pinned();
        fixture.append(name);
        let (_, message) =
            screen_journal::verify_inputs(&tasks[0], &mut Default::default()).unwrap_err();
        assert!(message.contains("byte limit"), "{message}");
    }
    // Content that was already invalid when pinned stays a task rejection.
    let fixture = PinFixture::new("fd-screen-pin-invalid");
    fs::write(fixture.scratch.0.join("box.json"), "{}").unwrap();
    let tasks = fixture.pinned();
    assert!(tasks[0].pins.is_some());
    let (result, _) = prepare_one(0, &tasks[0], false, 0, &mut Default::default()).unwrap();
    let (_, message) = result.err().expect("invalid box");
    assert!(message.contains("center"), "{message}");
}

/// Journaled rigid-ligand tasks sharing one receptor: they dispatch as one
/// ticket, so every write is submitted before the owner drains.
#[cfg(target_os = "linux")]
fn journaled_wave(dir: &Path, n: usize, db: bool) -> (ScreenArgs, Vec<TaskDef>) {
    let fixtures = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut args: Vec<String> = [
        "--manifest",
        "unused.json",
        "--out-dir",
        dir.to_str().unwrap(),
        "--resume",
        "--progress",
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
    .map(str::to_owned)
    .to_vec();
    if db {
        args.push("--result-db".to_owned());
    }
    let mut cfg = parse_args(&args).unwrap();
    let entries: Vec<_> = (0..n)
        .map(|i| {
            format!(
                r#"{{"task_id":"t{i}","ligand":"{fixtures}/rigid_ligand.fdmol","receptor":"{fixtures}/mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#
            )
        })
        .collect();
    let mut tasks = parse_manifest(&format!("[{}]", entries.join(",")), dir, &cfg).unwrap();
    let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
    let listed: Vec<_> = tasks.iter().map(|t| (t.ordinal, t.id.as_str())).collect();
    let journal = journal::Journal::open(dir, &plan, &listed).unwrap();
    for task in &mut tasks {
        task.journal_attempt = 1;
        task.dock.out_dir = journal
            .stage_path(task.ordinal, 1)
            .to_string_lossy()
            .into_owned();
    }
    if db {
        cfg.result_db = Some(result_db::resume(&journal, &BTreeMap::new()).unwrap());
    }
    cfg.journal = Some(Arc::new(Mutex::new(journal)));
    *cfg.progress.as_ref().unwrap().lock().unwrap() = Progress::new(n, 0, 0);
    (cfg, tasks)
}

#[cfg(target_os = "linux")]
fn journal_commits(dir: &Path) -> usize {
    fs::read_to_string(dir.join("journal.jsonl"))
        .unwrap()
        .lines()
        .filter(|line| {
            line.contains(r#""kind":"committed""#) || line.contains(r#""kind":"db_commit""#)
        })
        .count()
}

#[cfg(target_os = "linux")]
#[test]
fn noncanonical_history_does_not_take_the_publication_lock() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for db in [false, true] {
        let tmp = Scratch::new("fd-noncanonical-history");
        let (cfg, tasks) = journaled_wave(&tmp.0, 1, db);
        assert!(!cfg.canonical_results);
        let shared = Arc::clone(cfg.journal.as_ref().unwrap());
        // Poisoning makes an unintended lock fail immediately instead of hanging.
        assert!(std::thread::spawn(move || {
            let _guard = shared.lock().unwrap();
            panic!("poison the publication lock");
        })
        .join()
        .is_err());
        assert!(screen_journal::prior_attempts(&cfg, &tasks[0])
            .unwrap()
            .is_empty());
        // Actual journal operations must still fail closed.
        assert_eq!(
            screen_journal::intent(&cfg, &tasks[0]).unwrap_err(),
            exec_err("screen journal coordinator failed")
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn resume_keeps_unstarted_device_work_pending_and_reuses_completed_shards() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for db in [false, true] {
        let tmp = Scratch::new("fd-device-init-resume");
        let (mut cfg, tasks) = journaled_wave(&tmp.0, 2, db);
        // Use the CPU evaluator for a healthy worker and inject session failures.
        cfg.devices = vec![0, 1];
        let unavailable = |ordinal| Err(format!("unavailable-{ordinal}"));
        let error = drive_dynamic(&cfg, &tasks, unavailable).err().unwrap();
        assert_eq!(error.0, 1);
        assert!(error.1.contains("unavailable-0") && error.1.contains("unavailable-1"));
        assert_eq!(journal_commits(&tmp.0), 0);

        let error = drive_multi(&cfg, &tasks, |ordinal| match ordinal {
            0 => Ok(None),
            _ => unavailable(ordinal),
        })
        .err()
        .unwrap();
        assert_eq!(error.0, 1);
        assert!(error.1.contains("unavailable-1"));
        assert_eq!(journal_commits(&tmp.0), 1);
        {
            let journal = cfg.journal.as_ref().unwrap().lock().unwrap();
            let live = journal.terminal(0).unwrap();
            let disk = db.then(|| journal.replay_for_test().unwrap());
            let committed = if let Some(disk) = &disk {
                assert!(live.record().is_err());
                disk.terminal(0).unwrap()
            } else {
                live
            };
            let (row, _) = screen_journal::decode(committed).unwrap();
            assert_eq!(row.id, tasks[0].id);
            assert_eq!(row.status, "completed");
            assert!(row.total_evaluations > 0);
            assert_eq!(
                journal.attempt_work(0)[0].unwrap().search_evaluations,
                row.total_evaluations
            );
            assert!(journal.attempt_work(1).is_empty());
            assert!(journal.terminal(1).is_none());
        }
        assert!(!tmp.0.join("batch_manifest.json").exists());
        assert!(!tmp.0.join("results.parquet").exists());

        let retry = drive_dynamic(&cfg, &tasks[1..], |ordinal| match ordinal {
            0 => unavailable(ordinal),
            _ => Ok(None),
        })
        .unwrap();
        assert_eq!(retry.assigned_devices, vec![Some(1)]);
        assert!(retry.credits_released && retry.drained);
        assert_eq!(retry.records[0].id, tasks[1].id);
        assert_eq!(retry.records[0].status, "completed");
        assert!(retry.records[0].total_evaluations > 0);
        assert_eq!(journal_commits(&tmp.0), 2);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn writer_lost_mid_wave_commits_ready_prefix_and_returns_its_cause() {
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (db, valid) in [(false, 1), (false, 2), (true, 1), (true, 2)] {
        let tmp = Scratch::new("fd-lost-writer");
        let (cfg, tasks) = journaled_wave(&tmp.0, valid + 2, db);
        // With a rendezvous job channel the last send cannot succeed: it fails
        // only after the writer has queued every reply and gone.
        let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(0);
        let (acks_tx, acks_rx) = channel::<WorkerReply>();
        let writer = std::thread::spawn(move || {
            for _ in 0..valid {
                acks_tx.send(finish_job(jobs_rx.recv().unwrap())).unwrap();
            }
            let _failed = jobs_rx.recv().unwrap();
            acks_tx
                .send(Err((9, "injected writer failure".to_owned())))
                .unwrap();
        });
        let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));
        let error = drive_loop(
            &cfg,
            TaskView::whole(&tasks),
            None,
            &mut WorkerGrids::default(),
            |index, _| {
                prepare_one(index, &tasks[index], false, 0, &mut Default::default()).map(Some)
            },
            &mut queue,
            None,
        )
        .err()
        .unwrap();
        // Only the failed job stays outstanding; the unsent one is forgotten.
        let outstanding = queue.len();
        drop(queue);
        writer.join().unwrap();
        assert_eq!(
            (
                error,
                journal_commits(&tmp.0),
                cfg.progress.as_ref().unwrap().lock().unwrap().done,
                outstanding,
            ),
            ((9, "injected writer failure".to_owned()), valid, valid, 1),
            "db={db} valid={valid}"
        );
    }
}

/// A pipeline whose tasks have all finished search and hold output credits.
#[cfg(target_os = "linux")]
fn writing_wave(cfg: &ScreenArgs, tasks: &[TaskDef]) -> (StreamingPipeline, Vec<TaskAttempt>) {
    let n = tasks.len();
    let config = PipelineConfig {
        target_batch: n,
        max_wait: 0,
        host_items: n,
        output_items: n,
        host_bytes: 65536,
        output_bytes: 65536,
        staging_bytes: 16384,
        alignment: 1,
        seed: 1,
    };
    let device = DeviceCapacity {
        ordinal: 0,
        slots: 1,
        bytes: 65536,
        grid_entries: 1,
    };
    let mut pipe = StreamingPipeline::new(config, vec![device], (0..n as u64).map(TaskId)).unwrap();
    for (i, task) in tasks.iter().enumerate() {
        screen_journal::intent(cfg, task).unwrap();
        let mut spec = placeholder_spec(i);
        spec.key.grid_key = "g".into();
        pipe.admit(spec).unwrap();
        pipe.finish_preparation(TaskId(i as u64), Ok(()), 0)
            .unwrap();
    }
    let load = pipe.start_grid_load(0, "g", 16).unwrap();
    pipe.finish_grid_load(load, Ok(()), 0).unwrap();
    let ticket = pipe.dispatch(0).unwrap().unwrap();
    let completed = ticket
        .tasks
        .iter()
        .map(|a| (a.id, a.attempt, Ok(())))
        .collect();
    let writes = pipe
        .complete_batch(ticket.id, BatchOutcome::Finished(completed))
        .unwrap();
    assert_eq!(writes.len(), n);
    (pipe, writes)
}

#[cfg(target_os = "linux")]
fn wave_job(cfg: &ScreenArgs, tasks: &[TaskDef], attempt: TaskAttempt) -> WriteJob {
    let index = attempt.id.0 as usize;
    let (result, _) = prepare_one(index, &tasks[index], false, 0, &mut Default::default()).unwrap();
    let Ok((prepared, ..)) = result else {
        panic!("fixture must prepare")
    };
    let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
    let run = prepared.search(&grid, None, grid.charge).unwrap();
    let ligand_atoms = prepared.ligand_atom_count();
    let torsions = prepared.torsion_count();
    WriteJob {
        database: cfg
            .result_db
            .as_ref()
            .map(|db| (WriteDb::Text(Arc::clone(db)), usize::MAX, None)),
        parquet: None,
        attempt,
        id: tasks[index].id.clone(),
        prepared,
        run,
        cache: Cache::None,
        grid_nodes: grid.nodes(),
        backend: BackendKind::Cpu,
        ligand_atoms,
        torsions,
        ligand_bucket: ligand_bucket_name(ligand_atoms, torsions),
        refine_direct: cfg.refine_direct,
        refine_selection: cfg.refine_selection,
        profile_submitted: None,
        claim_output_dir: false,
    }
}

#[cfg(target_os = "linux")]
#[test]
fn failed_send_keeps_errors_and_releases_no_credit_before_sync() {
    const CAUSE: &str = "injected writer failure";
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (db, case) in [
        (false, "cause"),
        (true, "cause"),
        (false, "before_seal"),
        (true, "before_seal"),
        (true, "before_checkpoint_sync"),
        (true, "before_db_commit_sync"),
        (false, "stale"),
        (true, "stale"),
        (false, "no_reply"),
        (true, "no_reply"),
        // The reply channel may still be open: the owner must not wait on it.
        (false, "no_reply_open"),
        (true, "no_reply_open"),
        (true, "inline"),
        (true, "inline_prefix"),
    ] {
        let context = format!("db={db} case={case}");
        let tmp = Scratch::new("fd-failed-send");
        let (cfg, tasks) = journaled_wave(&tmp.0, 4, db);
        let (mut pipe, writes) = writing_wave(&cfg, &tasks);
        let view = TaskView::whole(&tasks);
        let jobs: Vec<_> = writes
            .into_iter()
            .map(|a| wave_job(&cfg, &tasks, a))
            .collect();
        screen_journal::observe(
            &cfg,
            tasks
                .iter()
                .zip(jobs.iter().map(|job| job.run.total_evaluations())),
        )
        .unwrap();
        let mut jobs = jobs.into_iter();
        let mut records: Vec<Option<TaskRecord>> = (0..4).map(|_| None).collect();
        let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
        let (acks_tx, acks_rx) = channel::<WorkerReply>();
        let inline = case.starts_with("inline");
        let mut queue = OutputQueue::new((!inline).then_some((jobs_tx, acks_rx)));

        if inline {
            let job = jobs.next().unwrap();
            queue
                .submit(job, &mut pipe, &mut records, (&cfg, view))
                .unwrap();
            if case == "inline_prefix" {
                let a = jobs.next().unwrap().attempt;
                queue.outstanding.insert(a.id, a.attempt);
                let error = queue
                    .accept_inline(
                        a.id,
                        Err((9, CAUSE.into())),
                        &mut pipe,
                        &mut records,
                        (&cfg, view),
                    )
                    .unwrap_err();
                assert_eq!(error, (9, CAUSE.into()));
                assert_eq!(journal_commits(&tmp.0), 1);
                assert_eq!(pipe.resources().output_items, 3);
                assert_eq!(records.iter().flatten().count(), 1);
                continue;
            }
            // A rejected row closes the database, so the next inline write fails.
            let row = TaskRecord::failed("x", "no_valid_pose", "", Cache::None);
            let db = cfg.result_db.as_ref().unwrap();
            assert!(result_db::append(db, &row, &BTreeMap::new()).is_err());
            let job = jobs.next().unwrap();
            let error = queue
                .submit(job, &mut pipe, &mut records, (&cfg, view))
                .unwrap_err();
            assert!(error.1.contains("result database is closed"), "{error:?}");
            assert!(records.iter().all(Option::is_none));
            assert_eq!(pipe.resources().output_items, 4);
            continue;
        }

        for index in 0..2 {
            queue
                .submit(jobs.next().unwrap(), &mut pipe, &mut records, (&cfg, view))
                .unwrap();
            let mut ack = finish_job(jobs_rx.recv().unwrap()).unwrap();
            if case == "stale" && index == 1 {
                ack.record.id = "wrong".into();
            }
            acks_tx.send(Ok(ack)).unwrap();
        }
        queue
            .submit(jobs.next().unwrap(), &mut pipe, &mut records, (&cfg, view))
            .unwrap();
        let _failed = jobs_rx.recv().unwrap();
        if !case.starts_with("no_reply") {
            acks_tx.send(Err((9, CAUSE.to_owned()))).unwrap();
        }
        drop(jobs_rx);
        let _open = (case == "no_reply_open").then_some(acks_tx);
        if case.starts_with("before_") {
            journal::FAIL_AT.with(|p| p.set(Some(case)));
        }
        let job = jobs.next().unwrap();
        let error = queue
            .submit(job, &mut pipe, &mut records, (&cfg, view))
            .unwrap_err();

        let committed = match case {
            "cause" => {
                assert_eq!(error, (9, CAUSE.to_owned()), "{context}");
                assert_eq!(queue.len(), 1, "{context}");
                2
            }
            "no_reply" | "no_reply_open" => {
                assert_eq!(error, (1, "output worker disconnected".to_owned()));
                assert_eq!(queue.len(), 1, "{context}");
                2
            }
            "stale" => {
                let expected = format!(
                    "stale or duplicate output acknowledgement; output writer also failed: {CAUSE}"
                );
                assert_eq!(error, (1, expected), "{context}");
                assert_eq!(queue.len(), 2, "{context}");
                1
            }
            _ => {
                // The first error seen stays first: a group already holds the
                // writer's error, a single commit fails before reading it.
                let (code, first, later) = if db {
                    (9, CAUSE, case)
                } else {
                    (1, case, CAUSE)
                };
                assert_eq!(error.0, code, "{context}: {}", error.1);
                let (at, then) = (error.1.find(first), error.1.find(later));
                assert!(at.is_some() && at < then, "{context}: {}", error.1);
                0
            }
        };
        assert!(!queue.outstanding.contains_key(&TaskId(3)), "{context}");
        assert!(records[2].is_none() && records[3].is_none(), "{context}");
        assert_eq!(records.iter().flatten().count(), committed, "{context}");
        assert_eq!(pipe.resources().output_items, 4 - committed, "{context}");
        assert_eq!(
            cfg.progress.as_ref().unwrap().lock().unwrap().done,
            committed,
            "{context}"
        );
        // An unsynced group may be in the file, but it has returned no credit.
        if case != "before_db_commit_sync" {
            assert_eq!(journal_commits(&tmp.0), committed, "{context}");
        }
    }
}

#[test]
fn screen_pose_ranking_and_torsion_bank_parse_cuda_plumbing_and_journal_digests() {
    let tmp = Scratch::new("fd-screen-emp-tb");
    let manifest_path = tmp.0.join("manifest.json");
    let f = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    let manifest_text = format!(
        r#"{{"schema_version":"fd-screen-manifest-v1","tasks":[{{"task_id":"t1","receptor":"{}","ligand":"{}","box_json":"{}"}}]}}"#,
        f.join("receptor.fdmol").display(),
        f.join("ligand.fdmol").display(),
        f.join("box.json").display()
    );
    fs::write(&manifest_path, &manifest_text).unwrap();

    let parse = |extra: &[&str]| -> Result<ScreenArgs, (u8, String)> {
        let mut args = vec![
            "--manifest".to_owned(),
            manifest_path.display().to_string(),
            "--out-dir".to_owned(),
            tmp.0.join("out").display().to_string(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        parse_args(&args)
    };

    // 1. Default flags match omitted flags in journal request digest.
    #[cfg(target_os = "linux")]
    {
        let mut omitted_cfg = parse(&["--backend", "cpu"]).unwrap();
        let mut explicit_cfg = parse(&[
            "--backend",
            "cpu",
            "--pose-ranking",
            "default",
            "--init-sampler",
            "random",
        ])
        .unwrap();
        let mut t_omit = parse_manifest(&manifest_text, &tmp.0, &omitted_cfg).unwrap();
        let mut t_expl = parse_manifest(&manifest_text, &tmp.0, &explicit_cfg).unwrap();
        omitted_cfg.resume = true;
        explicit_cfg.resume = true;
        let p_omit = screen_journal::plan(&omitted_cfg, &mut t_omit).unwrap();
        let p_expl = screen_journal::plan(&explicit_cfg, &mut t_expl).unwrap();
        assert_eq!(p_omit.digest, p_expl.digest);

        // Non-default pose-ranking / pool / refine / init-sampler all change the digest.
        let mut digests = BTreeSet::new();
        digests.insert(p_omit.digest);
        for extra in [
            &["--backend", "cpu", "--init-sampler", "torsion-bank"][..],
            &["--backend", "cpu", "--pose-ranking", "empirical-core-v1"][..],
            &[
                "--backend",
                "cpu",
                "--pose-ranking",
                "empirical-core-v1",
                "--pose-ranking-pool",
                "12",
            ][..],
            &[
                "--backend",
                "cpu",
                "--pose-ranking",
                "empirical-core-v1-refine",
                "--empirical-refine-top-k",
                "5",
                "--empirical-refine-evals",
                "16",
            ][..],
            &[
                "--backend",
                "cpu",
                "--init-sampler",
                "torsion-bank",
                "--pose-ranking",
                "empirical-core-v1",
            ][..],
        ] {
            let mut c = parse(extra).unwrap();
            c.resume = true;
            let mut ts = parse_manifest(&manifest_text, &tmp.0, &c).unwrap();
            let p = screen_journal::plan(&c, &mut ts).unwrap();
            assert!(
                digests.insert(p.digest),
                "duplicate journal digest for {extra:?}"
            );
        }
    }

    // 2. CUDA host-controlled MC, resident-wide@1, and ragged resident MC all plumb
    //    wide-pool search_cfg.num_modes and torsion-bank initial_poses cleanly.
    for extra in [
        &[
            "--backend",
            "cuda",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "4",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--init-sampler",
            "torsion-bank",
            "--pose-ranking",
            "empirical-core-v1",
        ][..],
        &[
            "--backend",
            "cuda",
            "--policy-preset",
            "resident-wide@1",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "4",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--init-sampler",
            "torsion-bank",
            "--pose-ranking",
            "empirical-core-v1",
            "--pose-ranking-pool",
            "12",
        ][..],
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--ragged-mc",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "4",
            "--local-evals",
            "32",
            "--num-modes",
            "5",
            "--init-sampler",
            "torsion-bank",
            "--pose-ranking",
            "empirical-rank-v2-fitted-refine",
            "--empirical-refine-top-k",
            "4",
            "--empirical-refine-evals",
            "16",
        ][..],
    ] {
        let cfg = parse(extra).unwrap();
        let tasks = parse_manifest(&manifest_text, &tmp.0, &cfg).unwrap();
        assert_eq!(tasks.len(), 1);
        let prepared = PreparedDock::prepare(&tasks[0].dock).unwrap();
        let expected_pool = cfg.pose_ranking_pool.unwrap_or(20).max(cfg.num_modes);
        assert_eq!(prepared.search_config().num_modes, expected_pool);
        assert_eq!(prepared.cfg.num_modes, cfg.num_modes);
        assert!(prepared.search_config().initial_poses.is_none());
        let torsions = prepared.search_config().initial_torsions.as_ref().unwrap();
        assert_eq!(torsions.len(), 4);
        assert_eq!(prepared.search_config().max_init_retries_per_chain, 4);
        let spec = task_spec(0, &prepared, "grid-key", cfg.ragged_mc).unwrap();
        assert_eq!(spec.budget.retained_candidates, expected_pool as u32);
    }

    // 3. Invalid combinations fail closed with exit 2.
    let parquet_out = tmp.0.join("pq");
    for bad in [
        &[
            "--backend",
            "cpu",
            "--scoring",
            "vinardo",
            "--pose-ranking",
            "empirical-core-v1",
        ][..],
        &[
            "--backend",
            "cpu",
            "--search-strategy",
            "lga",
            "--init-sampler",
            "torsion-bank",
        ][..],
        &[
            "--backend",
            "cuda",
            "--search-strategy",
            "csa",
            "--init-sampler",
            "torsion-bank",
        ][..],
        &[
            "--backend",
            "cpu",
            "--pose-ranking",
            "default",
            "--pose-ranking-pool",
            "16",
        ][..],
        &[
            "--backend",
            "cpu",
            "--pose-ranking",
            "empirical-core-v1",
            "--empirical-refine-top-k",
            "5",
        ][..],
        &[
            "--backend",
            "cpu",
            "--pose-ranking",
            "empirical-core-v1",
            "--empirical-refine-evals",
            "16",
        ][..],
        &[
            "--backend",
            "cpu",
            "--pose-ranking",
            "empirical-core-v1-refine",
            "--empirical-refine-evals",
            "300",
        ][..],
        &[
            "--backend",
            "cuda",
            "--policy-preset",
            "legacy@1",
            "--init-sampler",
            "halton",
        ][..],
        &[
            "--backend",
            "cpu",
            "--parquet-dir",
            parquet_out.to_str().unwrap(),
            "--result-schema",
            "v1",
            "--refine-direct",
            "rescore",
            "--pose-ranking",
            "empirical-core-v1",
        ][..],
    ] {
        let Err(err) = parse(bad) else {
            panic!("expected error for {bad:?}");
        };
        assert_eq!(err.0, 2, "expected exit 2 for {bad:?}, got {err:?}");
    }
}

#[test]
fn send_output_job_profiles_immediate_full_and_disconnected_deterministically() {
    // 1. Unprofiled path uses blocking send directly and leaves stage_profile untouched.
    {
        let (tx, rx) = sync_channel::<u32>(1);
        let mut profile = BTreeMap::new();
        let mut try_calls = 0usize;
        let mut send_calls = 0usize;
        send_output_job_with(
            10,
            None,
            &mut profile,
            |job| {
                try_calls += 1;
                tx.try_send(job)
            },
            |job| {
                send_calls += 1;
                tx.send(job)
            },
        )
        .unwrap();
        assert_eq!((try_calls, send_calls), (0, 1));
        assert_eq!(rx.recv().unwrap(), 10);
        assert!(profile.is_empty());

        drop(rx);
        let err = send_output_job(&tx, 11, None, &mut profile).unwrap_err();
        assert_eq!(err.0, 11);
        assert!(profile.is_empty());
    }

    // 2. Profiled immediate fast path succeeds in try_send without recording blocked time.
    {
        let (tx, rx) = sync_channel::<u32>(1);
        let mut profile = BTreeMap::new();
        let mut try_calls = 0usize;
        let mut send_calls = 0usize;
        send_output_job_with(
            20,
            Some(Instant::now()),
            &mut profile,
            |job| {
                try_calls += 1;
                tx.try_send(job)
            },
            |job| {
                send_calls += 1;
                tx.send(job)
            },
        )
        .unwrap();
        assert_eq!((try_calls, send_calls), (1, 0));
        assert_eq!(rx.recv().unwrap(), 20);
        assert!(profile.contains_key("threaded_submit_call"));
        assert!(!profile.contains_key("threaded_submit_blocked"));
    }

    // 3. Profiled Full path falls back to blocking send and accumulates blocked time separately.
    {
        let (tx, rx) = sync_channel::<u32>(1);
        let mut profile = BTreeMap::new();
        for (occupied, next) in [(1, 2), (3, 4)] {
            tx.send(occupied).unwrap();
            let prev_blocked = profile.get("threaded_submit_blocked").copied();
            let prev_call = profile.get("threaded_submit_call").copied();
            let mut try_calls = 0usize;
            let mut send_calls = 0usize;
            send_output_job_with(
                next,
                Some(Instant::now()),
                &mut profile,
                |job| {
                    try_calls += 1;
                    tx.try_send(job)
                },
                |job| {
                    send_calls += 1;
                    assert_eq!(rx.recv().unwrap(), occupied);
                    tx.send(job)
                },
            )
            .unwrap();
            assert_eq!((try_calls, send_calls), (1, 1));
            assert_eq!(rx.recv().unwrap(), next);
            let blocked = profile["threaded_submit_blocked"];
            let call = profile["threaded_submit_call"];
            assert!(blocked <= call);
            if let Some(prev) = prev_blocked {
                assert!(blocked >= prev);
            }
            if let Some(prev) = prev_call {
                assert!(call >= prev);
            }
        }
    }

    // 4. Profiled Full followed by disconnect returns SendError without mutating stage_profile.
    {
        let (tx, rx) = sync_channel::<u32>(1);
        tx.send(99).unwrap();
        let mut profile = BTreeMap::new();
        let err = send_output_job_with(
            100,
            Some(Instant::now()),
            &mut profile,
            |job| tx.try_send(job),
            |job| {
                drop(rx);
                tx.send(job)
            },
        )
        .unwrap_err();
        assert_eq!(err.0, 100);
        assert!(profile.is_empty());
    }

    // 5. Profiled immediate disconnect returns SendError without calling send or mutating profile.
    {
        let (tx, rx) = sync_channel::<u32>(1);
        drop(rx);
        let mut profile = BTreeMap::new();
        let mut try_calls = 0usize;
        let mut send_calls = 0usize;
        let err = send_output_job_with(
            30,
            Some(Instant::now()),
            &mut profile,
            |job| {
                try_calls += 1;
                tx.try_send(job)
            },
            |job| {
                send_calls += 1;
                tx.send(job)
            },
        )
        .unwrap_err();
        assert_eq!(err.0, 30);
        assert_eq!((try_calls, send_calls), (1, 0));
        assert!(profile.is_empty());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn profiled_disconnected_submit_removes_outstanding_and_drains_prefix() {
    const CAUSE: &str = "injected profiled writer failure";
    let _guard = journal::JOURNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let tmp = Scratch::new("fd-profiled-disconnect");
    let (mut cfg, tasks) = journaled_wave(&tmp.0, 3, false);
    cfg.profile_stages = true;
    let (mut pipe, writes) = writing_wave(&cfg, &tasks);
    let view = TaskView::whole(&tasks);
    let jobs: Vec<_> = writes
        .into_iter()
        .map(|a| {
            let mut job = wave_job(&cfg, &tasks, a);
            job.profile_submitted = Some(Instant::now());
            job
        })
        .collect();
    screen_journal::observe(
        &cfg,
        tasks
            .iter()
            .zip(jobs.iter().map(|job| job.run.total_evaluations())),
    )
    .unwrap();
    let mut jobs = jobs.into_iter();
    let mut records: Vec<Option<TaskRecord>> = (0..3).map(|_| None).collect();
    let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
    let (acks_tx, acks_rx) = channel::<WorkerReply>();
    let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));

    // First job succeeds and queues its ack.
    queue
        .submit(jobs.next().unwrap(), &mut pipe, &mut records, (&cfg, view))
        .unwrap();
    let ack = finish_job(jobs_rx.recv().unwrap()).unwrap();
    acks_tx.send(Ok(ack)).unwrap();

    // Second job is accepted by the worker, which then fails and drops jobs_rx.
    queue
        .submit(jobs.next().unwrap(), &mut pipe, &mut records, (&cfg, view))
        .unwrap();
    let _failed = jobs_rx.recv().unwrap();
    acks_tx.send(Err((9, CAUSE.to_owned()))).unwrap();
    drop(jobs_rx);

    // Third profiled submit hits TrySendError::Disconnected, removes TaskId(2)
    // from outstanding, drains the ready prefix (TaskId(0)), and returns CAUSE.
    let error = queue
        .submit(jobs.next().unwrap(), &mut pipe, &mut records, (&cfg, view))
        .unwrap_err();
    assert_eq!(error, (9, CAUSE.to_owned()));
    assert!(!queue.outstanding.contains_key(&TaskId(2)));
    assert_eq!(queue.len(), 1);
    assert!(records[0].is_some() && records[1].is_none() && records[2].is_none());
    assert_eq!(pipe.resources().output_items, 2);
    assert!(queue.stage_profile.contains_key("threaded_submit_call"));
    assert!(!queue.stage_profile.contains_key("threaded_submit_blocked"));
}
