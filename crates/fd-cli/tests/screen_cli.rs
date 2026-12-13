//! `ferrumdock screen` end-to-end: receptor-grid reuse, per-task isolation,
//! bounded grid-cache eviction, manifest validation and exit semantics.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, Float64Array, ListArray, StringArray, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn complex_file(id: &str, name: &str) -> String {
    format!(
        "{}/../../fixtures/pdb_complexes/{id}/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn scratch(label: &str) -> PathBuf {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::io::ErrorKind;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    // Exclusive create_dir rejects existing paths so callers clean up only owned directories.
    for attempt in 0..256_u32 {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(pid);
        hasher.write_usize(seq);
        hasher.write_u32(attempt);
        hasher.write_u128(nanos);
        let nonce = hasher.finish();
        let name = format!("ferrumdock-screen-{label}-{pid}-{seq}-{nonce:016x}");
        let dir = base.join(name);
        match fs::create_dir(&dir) {
            Ok(()) => return dir,
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("create scratch {} ({err})", dir.display()),
        }
    }
    panic!(
        "exhausted exclusive scratch directory attempts for {label} in {}",
        base.display()
    );
}

/// One manifest entry docking the ligand of `complex` into its own box.
fn task(id: &str, complex: &str, extra: &str) -> String {
    format!(
        r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box_json": "{}"{extra}}}"#,
        complex_file(complex, "receptor.fdmol"),
        complex_file(complex, "ligand.fdmol"),
        complex_file(complex, "box.json"),
    )
}

fn write_manifest(dir: &Path, tasks: &[String]) -> String {
    let path = dir.join("manifest.json");
    fs::write(&path, format!("{{\"tasks\": [{}]}}", tasks.join(",\n"))).unwrap();
    path.to_str().unwrap().to_owned()
}

fn screen(manifest: &str, out_dir: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "screen",
        "--manifest",
        manifest,
        "--out-dir",
        out_dir.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    bin(&args)
}

fn stdout_count(output: &Output, name: &str) -> usize {
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap_or_else(|| panic!("missing {name} in {text}"))
        .parse()
        .unwrap()
}

/// Rows of `batch_summary.tsv` keyed by column name.
fn summary_rows(dir: &Path) -> Vec<std::collections::BTreeMap<String, String>> {
    let text = fs::read_to_string(dir.join("batch_summary.tsv")).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .map(|line| {
            header
                .iter()
                .map(|h| (*h).to_owned())
                .zip(line.split('\t').map(str::to_owned))
                .collect()
        })
        .collect()
}

const FAST: [&str; 10] = [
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
];

#[test]
fn cpu_screen_records_resolved_thread_budget_without_changing_task_identity() {
    let dir = scratch("cpu-budget");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let mut task_manifests = Vec::new();
    for (name, extra, threads, source) in [
        ("auto", &[][..], 1, "slurm-cpus-per-task"),
        ("override", &["--cpu-threads", "2"][..], 2, "explicit"),
    ] {
        let out_dir = dir.join(name);
        let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .args(["screen", "--backend", "cpu", "--manifest", &manifest])
            .arg("--out-dir")
            .arg(&out_dir)
            .args(FAST)
            .args(extra)
            .env("SLURM_CPUS_PER_TASK", "1")
            .env("SLURM_CPUS_ON_NODE", "32")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
        let task = fs::read_to_string(out_dir.join("tasks/a/manifest.json")).unwrap();
        for artifact in [&batch, &task] {
            assert!(artifact.contains(&format!("    \"cpu_threads\": {threads},")));
            assert!(artifact.contains(&format!("    \"cpu_threads_source\": \"{source}\",")));
        }
        task_manifests.push(task);
    }
    let ids: Vec<_> = task_manifests
        .iter()
        .map(|manifest| {
            manifest
                .lines()
                .find(|line| line.trim_start().starts_with("\"config_sha256\":"))
                .unwrap()
        })
        .collect();
    assert_eq!(ids[0], ids[1]);
    fs::remove_dir_all(dir).unwrap();
}

fn manifest_ms(manifest: &str, key: &str) -> f64 {
    let prefix = format!("\"{key}\": ");
    manifest
        .lines()
        .find_map(|l| l.trim().strip_prefix(prefix.as_str()))
        .map(|v| v.trim_end_matches(',').parse().unwrap())
        .unwrap_or_else(|| panic!("{key} in manifest"))
}

fn manifest_grid_build_ms(manifest: &str) -> f64 {
    manifest_ms(manifest, "grid_build_ms")
}

fn assert_task_artifacts(out_dir: &Path, id: &str) {
    let dir = out_dir.join("tasks").join(id);
    for name in ["poses.pdbqt", "poses.sdf", "scores.tsv", "manifest.json"] {
        let path = dir.join(name);
        assert!(path.is_file(), "{}", path.display());
        assert!(fs::metadata(&path).unwrap().len() > 0);
    }
    let manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"status\": \"completed\""));
}

#[test]
fn screen_legacy_preset_preserves_default_science_and_pose_artifacts() {
    let dir = scratch("legacy-preset");
    // Keep the CPU fixture grid small while exercising all scientific defaults.
    let sample = format!(
        r#"{{"task_id": "sample", "receptor": "{}", "ligand": "{}",
             "box": {{"center": [-1.8555, 14.366, 16.748], "size": [8, 8, 8]}}}}"#,
        complex_file("3ptb", "receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
    );
    let manifest = write_manifest(&dir, &[sample]);
    let default_dir = dir.join("default");
    let preset_dir = dir.join("preset");
    for (out_dir, options) in [
        (&default_dir, &["--cpu-threads", "1"][..]),
        (&preset_dir, &["--cpu-threads", "1", "--preset", "legacy@1"]),
    ] {
        let output = screen(&manifest, out_dir, options);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout_count(&output, "tasks_completed"), 1);
        assert_task_artifacts(out_dir, "sample");

        let report = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
        assert_eq!(
            report.contains("\"preset\": \"legacy@1\""),
            out_dir == &preset_dir
        );
        let manifest = fs::read_to_string(out_dir.join("tasks/sample/manifest.json")).unwrap();
        assert!(report.contains("\"refine_direct\": \"none\","));
        for entry in [
            "\"backend\": \"cpu\",",
            "\"seed\": 0,",
            "\"scoring_profile\": \"vina\",",
            "\"grid_spacing_angstrom\": 0.375000,",
            "\"search_execution\": \"host-mc\",",
            "\"search_strategy\": \"mc-chains@1\",",
            "\"optimizer\": \"opt00\",",
            "\"rng_policy\": \"pcg64-host-v1\",",
            "\"rmsd_metric\": \"direct\",",
            "\"chains_requested\": 8,",
            "\"mc_proposals_requested\": 360,",
            "\"local_max_evaluations\": 128,",
            "\"num_modes_requested\": 9,",
        ] {
            assert!(manifest.contains(entry), "missing {entry} in {manifest}");
        }
    }
    for artifact in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
        let path = Path::new("tasks/sample").join(artifact);
        assert_eq!(
            fs::read(default_dir.join(&path)).unwrap(),
            fs::read(preset_dir.join(&path)).unwrap(),
            "{artifact}"
        );
    }
    let identity = |dir: &Path| {
        let manifest = fs::read_to_string(dir.join("tasks/sample/manifest.json")).unwrap();
        manifest
            .lines()
            .filter(|line| line.contains("\"run_id\":") || line.contains("\"config_sha256\":"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let default_identity = identity(&default_dir);
    assert_eq!(default_identity.len(), 2);
    assert_eq!(default_identity, identity(&preset_dir));
    let mut default_rows = summary_rows(&default_dir);
    let mut preset_rows = summary_rows(&preset_dir);
    default_rows[0].remove("total_ms");
    preset_rows[0].remove("total_ms");
    assert_eq!(default_rows, preset_rows);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_legacy_preset_respects_cli_and_task_overrides() {
    let dir = scratch("legacy-preset-overrides");
    let manifest = write_manifest(
        &dir,
        &[
            task("inherited", "3ptb", ""),
            task(
                "overridden",
                "3ptb",
                r#", "seed": 29, "mc_steps": 2, "local_evals": 24, "num_modes": 1"#,
            ),
        ],
    );
    let out_dir = dir.join("out");
    let output = screen(
        &manifest,
        &out_dir,
        &[
            &FAST[..],
            &[
                "--preset",
                "legacy@1",
                "--seed",
                "17",
                "--optimizer",
                "opt01",
                "--scoring",
                "vinardo",
            ],
        ]
        .concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 2);
    let report = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    assert!(report.contains("\"optimizer\": \"opt01\""));
    assert!(report.contains("\"scoring_profile\": \"vinardo\""));
    for (id, seed, proposals, evaluations, modes) in
        [("inherited", 17, 6, 32, 3), ("overridden", 29, 4, 24, 1)]
    {
        assert_task_artifacts(&out_dir, id);
        let manifest =
            fs::read_to_string(out_dir.join("tasks").join(id).join("manifest.json")).unwrap();
        for entry in [
            format!("\"seed\": {seed},"),
            "\"chains_requested\": 2,".to_owned(),
            format!("\"mc_proposals_requested\": {proposals},"),
            format!("\"local_max_evaluations\": {evaluations},"),
            format!("\"num_modes_requested\": {modes},"),
        ] {
            assert!(
                manifest.contains(&entry),
                "task {id} missing {entry} in {manifest}"
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_rejects_invalid_preset_requests_before_opening_manifest() {
    let dir = scratch("invalid-preset");
    let manifest = dir.join("missing.json");
    let out_dir = dir.join("out");
    for (options, diagnostic) in [
        (
            &["--preset", "legacy@2"][..],
            "unsupported --preset 'legacy@2'",
        ),
        (&["--preset", "legacy"], "unsupported --preset 'legacy'"),
        (
            &["--preset", "legacy@1", "--preset", "legacy@1"],
            "duplicate option '--preset'",
        ),
        (&["--preset", "legacy@1", "--scoring", "gnina"], "gnina"),
        (
            &[
                "--preset",
                "legacy@1",
                "--backend",
                "cuda",
                "--resident-mc",
                "--optimizer",
                "opt02",
            ],
            "opt00",
        ),
    ] {
        let output = screen(manifest.to_str().unwrap(), &out_dir, options);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{options:?}: {stderr}");
        assert!(stderr.contains(diagnostic), "{options:?}: {stderr}");
        assert!(!out_dir.exists());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_builds_each_receptor_grid_once_and_isolates_task_outputs() {
    let dir = scratch("reuse");
    let manifest = write_manifest(
        &dir,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
            task("c", "3ptb", r#", "seed": 3, "num_modes": 2"#),
        ],
    );
    let out_dir = dir.join("out");
    let output = screen(
        &manifest,
        &out_dir,
        &[&FAST[..], &["--optimizer", "opt01"]].concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_total"), 3);
    assert_eq!(stdout_count(&output, "tasks_completed"), 3);
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 1);
    assert!(stdout_count(&output, "grid_cache_hits") >= 1);
    assert_eq!(stdout_count(&output, "grid_cache_hits"), 2);
    for id in ["a", "b", "c"] {
        assert_task_artifacts(&out_dir, id);
    }
    let rows = summary_rows(&out_dir);
    assert_eq!(rows.len(), 3);
    let caches: Vec<&str> = rows.iter().map(|r| r["grid_cache"].as_str()).collect();
    assert_eq!(caches.iter().filter(|c| **c == "miss").count(), 1);
    assert_eq!(caches.iter().filter(|c| **c == "hit").count(), 2);
    assert!(rows.iter().all(|r| r["status"] == "completed"));
    // Per-task overrides reach the task manifests; cache state is recorded.
    let task_c = fs::read_to_string(out_dir.join("tasks/c/manifest.json")).unwrap();
    assert!(task_c.contains("\"seed\": 3"));
    assert!(task_c.contains("\"num_modes\": 2"));
    assert!(task_c.contains("\"scoring_profile\": \"vina\""));
    // Shared grid time is charged to the miss task only.
    let mut task_total_sum = 0.0;
    for row in &rows {
        let manifest = fs::read_to_string(
            out_dir
                .join("tasks")
                .join(&row["task_id"])
                .join("manifest.json"),
        )
        .unwrap();
        let build_ms = manifest_grid_build_ms(&manifest);
        match row["grid_cache"].as_str() {
            "hit" => assert_eq!(build_ms, 0.0, "{}", row["task_id"]),
            _ => assert!(build_ms > 0.0, "{}", row["task_id"]),
        }
        // Per-task total covers only this task's own phases (values are
        // printed with 3 decimals, hence the rounding slack).
        let total = manifest_ms(&manifest, "total_ms");
        let phases =
            build_ms + manifest_ms(&manifest, "search_ms") + manifest_ms(&manifest, "write_ms");
        assert!(
            total + 0.005 >= phases,
            "{}: total {total} < phases {phases}",
            row["task_id"]
        );
        assert!(total >= build_ms, "{}", row["task_id"]);
        task_total_sum += total;
    }
    let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    // Tasks run sequentially, so per-task totals cannot exceed batch wall
    // time; a cumulative-from-start clock would overshoot it.
    assert!(task_total_sum <= manifest_ms(&batch, "total_ms") + 0.01);
    assert!(batch.contains("\"schema_version\": \"fd-screen-batch-v1\""));
    assert!(batch.contains("\"hits\": 2"));
    assert!(batch.contains("\"misses\": 1"));
    assert!(batch.contains("\"pipeline_drained\": true"));
    assert!(batch.contains("\"credits_released\": true"));
    assert!(batch.contains("\"completed\": 3"));
    assert!(batch.contains("\"stage_timing_ms\": {"));
    assert!(batch.contains("\"ligand_buckets\": ["));
    assert!(batch.contains("\"bucket\": \"le16_t0-2\""));
    assert!(batch.contains("\"ligand_bucket\": \"le16_t0-2\""));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("prepare_ms_total = "));
    assert!(stdout.contains("grid_build_ms_total = "));
    assert!(stdout.contains("search_ms_total = "));
    assert!(stdout.contains("write_ms_total = "));
    assert!(stdout.contains("throughput_tasks_per_sec = "));
    assert!(stdout.contains("ligand_buckets = le16_t0-2:3(3/3 ok"));

    // A cached-grid task equals a standalone dock with the same inputs.
    let single = dir.join("single");
    let dock = bin(&[
        "dock",
        "--receptor",
        &complex_file("3ptb", "receptor.fdmol"),
        "--ligand",
        &complex_file("3ptb", "ligand.fdmol"),
        "--box-json",
        &complex_file("3ptb", "box.json"),
        "--out-dir",
        single.to_str().unwrap(),
        "--seed",
        "2",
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
        "--optimizer",
        "opt01",
    ]);
    assert!(dock.status.success());
    assert_eq!(
        fs::read_to_string(single.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_dir.join("tasks/b/poses.pdbqt")).unwrap()
    );

    // Existing artifacts are protected unless --overwrite is given.
    let again = screen(&manifest, &out_dir, &FAST);
    assert_eq!(again.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&again.stderr).contains("--overwrite"));
    let overwritten = screen(&manifest, &out_dir, &[&FAST[..], &["--overwrite"]].concat());
    assert!(overwritten.status.success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_isolates_failed_tasks_and_reports_nonzero_exit() {
    let dir = scratch("partial");
    let tiny = format!(
        r#"{{"task_id": "tiny", "receptor": "{}", "ligand": "{}", "box": {{"center": [-1.8555, 14.366, 16.748], "size": [0.5, 0.5, 0.5]}}}}"#,
        complex_file("3ptb", "receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
    );
    let missing = format!(
        r#"{{"task_id": "missing", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
        complex_file("3ptb", "no-such-receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
        complex_file("3ptb", "box.json"),
    );
    let manifest = write_manifest(
        &dir,
        &[
            task("good-1", "3ptb", ""),
            tiny,
            missing,
            task("good-2", "3ptb", r#", "seed": 9"#),
        ],
    );
    let out_dir = dir.join("out");
    let output = screen(&manifest, &out_dir, &FAST);
    // Exit 1 because tasks failed, yet the batch files are written.
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("task tiny: failed (no_valid_pose)"),
        "{stderr}"
    );
    assert!(
        stderr.contains("task missing: failed (preparation)"),
        "{stderr}"
    );
    assert!(stderr.contains("2 of 4 tasks did not complete"));
    assert_eq!(stdout_count(&output, "tasks_completed"), 2);
    assert_eq!(stdout_count(&output, "tasks_failed"), 2);
    assert_task_artifacts(&out_dir, "good-1");
    assert_task_artifacts(&out_dir, "good-2");

    let rows = summary_rows(&out_dir);
    let by_id = |id: &str| rows.iter().find(|r| r["task_id"] == id).unwrap();
    assert_eq!(by_id("good-1")["status"], "completed");
    assert_eq!(by_id("good-2")["status"], "completed");
    assert_eq!(by_id("tiny")["status"], "failed");
    assert_eq!(by_id("tiny")["failure_kind"], "no_valid_pose");
    assert_eq!(by_id("missing")["status"], "failed");
    assert_eq!(by_id("missing")["failure_kind"], "preparation");
    assert!(by_id("missing")["message"].contains("no-such-receptor"));
    assert_eq!(by_id("tiny")["best_reported_score"], "NA");
    // A failed task never leaves poses behind; no_valid_pose keeps its diagnosis.
    assert!(!out_dir.join("tasks/tiny/poses.pdbqt").exists());
    let tiny_manifest = fs::read_to_string(out_dir.join("tasks/tiny/manifest.json")).unwrap();
    assert!(tiny_manifest.contains("\"status\": \"no_valid_pose\""));
    // Search work spent before the failure stays visible in the batch records.
    let tiny_evals: u64 = by_id("tiny")["total_evaluations"].parse().unwrap();
    assert!(tiny_evals > 0, "{tiny_evals}");
    assert!(
        tiny_manifest.contains(&format!("\"total_evaluations\": {tiny_evals}")),
        "{tiny_manifest}"
    );
    assert!(!out_dir.join("tasks/missing").exists());
    let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"tasks_total\": 4"));
    assert!(batch.contains("\"completed\": 2"));
    assert!(batch.contains("\"failed\": 2"));
    assert!(batch.contains("\"pipeline_drained\": true"));
    assert!(batch.contains("\"credits_released\": true"));
    assert!(batch.contains(&format!("\"total_evaluations\": {tiny_evals}")));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_overwrite_never_leaves_stale_completion_artifacts() {
    let dir = scratch("stale");
    let out_dir = dir.join("out");
    let small_box = r#", "box": {"center": [-1.8555, 14.366, 16.748], "size": [0.5, 0.5, 0.5]}"#;
    let inline = |id: &str, receptor: &str, boxed: bool| {
        let box_part = if boxed {
            small_box.trim_start_matches(", ").to_owned()
        } else {
            format!(r#""box_json": "{}""#, complex_file("3ptb", "box.json"))
        };
        format!(
            r#"{{"task_id": "{id}", "receptor": "{receptor}", "ligand": "{}", {box_part}}}"#,
            complex_file("3ptb", "ligand.fdmol"),
        )
    };
    let receptor = complex_file("3ptb", "receptor.fdmol");

    let first = write_manifest(
        &dir,
        &[
            inline("t1", &receptor, false),
            inline("t1_small", &receptor, false),
        ],
    );
    let output = screen(&first, &out_dir, &FAST);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_task_artifacts(&out_dir, "t1");
    assert_task_artifacts(&out_dir, "t1_small");

    let missing = complex_file("3ptb", "no-such-receptor.fdmol");
    let second = write_manifest(
        &dir,
        &[
            inline("t1", &missing, false),
            inline("t1_small", &receptor, true),
        ],
    );
    let output = screen(&second, &out_dir, &[&FAST[..], &["--overwrite"]].concat());
    assert_eq!(output.status.code(), Some(1));
    let t1 = out_dir.join("tasks/t1");
    assert!(!t1.join("manifest.json").exists());
    assert!(!t1.join("poses.pdbqt").exists());
    let small = out_dir.join("tasks/t1_small");
    assert!(!small.join("poses.pdbqt").exists());
    assert!(!small.join("poses.sdf").exists());
    let small_manifest = fs::read_to_string(small.join("manifest.json")).unwrap();
    assert!(small_manifest.contains("\"status\": \"no_valid_pose\""));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_evicts_grids_cleanly_under_a_bounded_cache() {
    let dir = scratch("evict");
    let manifest = write_manifest(
        &dir,
        &[
            task("p1", "3ptb", ""),
            task("s1", "1stp", ""),
            task("p2", "3ptb", r#", "seed": 4"#),
        ],
    );
    let out_dir = dir.join("out");
    let output = screen(
        &manifest,
        &out_dir,
        &[
            &FAST[..],
            &["--grid-cache-entries", "1", "--max-inflight", "1"],
        ]
        .concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 3);
    // One resident grid and one task in flight: every task rebuilds its grid.
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 3);
    assert_eq!(stdout_count(&output, "grid_cache_hits"), 0);
    assert!(stdout_count(&output, "grid_evictions") >= 2);
    for id in ["p1", "s1", "p2"] {
        assert_task_artifacts(&out_dir, id);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_rejects_bad_manifests_and_options_before_running_anything() {
    let dir = scratch("invalid");
    let out_dir = dir.join("out");
    let ok_task = task("ok", "3ptb", "");
    let cases: Vec<(&str, String)> = vec![
        ("duplicate", format!("{{\"tasks\": [{ok_task}, {ok_task}]}}")),
        (
            "escape",
            r#"{"tasks": [{"task_id": "e", "receptor": "../r.fdmol", "ligand": "l.fdmol", "box_json": "b.json"}]}"#
                .to_owned(),
        ),
        (
            "bad-id",
            r#"{"tasks": [{"task_id": "../x", "receptor": "r", "ligand": "l", "box_json": "b"}]}"#
                .to_owned(),
        ),
        (
            "unknown-key",
            format!(
                "{{\"tasks\": [{}]}}",
                task("u", "3ptb", r#", "exhaustive": 3"#)
            ),
        ),
        (
            "two-boxes",
            format!(
                "{{\"tasks\": [{}]}}",
                task("u", "3ptb", r#", "box": {"center": [0,0,0], "size": [9,9,9]}"#)
            ),
        ),
        (
            "huge-budget",
            format!(
                "{{\"tasks\": [{}]}}",
                task(
                    "h",
                    "3ptb",
                    r#", "exhaustiveness": 2, "mc_steps": 9007199254740992, "local_evals": 9007199254740992"#
                )
            ),
        ),
        (
            "zero-box",
            format!(
                r#"{{"tasks": [{{"task_id": "z", "receptor": "{}", "ligand": "{}", "box": {{"center": [0,0,0], "size": [0, 9, 9]}}}}]}}"#,
                complex_file("3ptb", "receptor.fdmol"),
                complex_file("3ptb", "ligand.fdmol"),
            ),
        ),
        ("missing-field", r#"{"tasks": [{"task_id": "m"}]}"#.to_owned()),
        ("empty", r#"{"tasks": []}"#.to_owned()),
        ("not-json", "tasks: []".to_owned()),
        ("truncated", format!("{{\"tasks\": [{ok_task}")),
    ];
    for (label, text) in cases {
        let path = dir.join(format!("{label}.json"));
        fs::write(&path, text).unwrap();
        let output = screen(path.to_str().unwrap(), &out_dir, &FAST);
        assert_eq!(output.status.code(), Some(2), "{label}");
        assert!(output.stdout.is_empty(), "{label}");
        assert!(!out_dir.exists(), "{label} must not create output");
        assert!(
            !String::from_utf8_lossy(&output.stderr).contains("panicked"),
            "{label}"
        );
    }
    let good = write_manifest(&dir, &[ok_task]);
    for extra in [
        &["--max-inflight", "0"][..],
        &["--grid-cache-entries", "0"],
        &["--backend", "tpu"],
        &["--optimizer", "opt09"],
        &["--scoring", "gnina"],
        &["--device-ordinal", "0"],
        &["--spacing", "-1"],
        &["--seed", "-1"],
        &["--bogus"],
        &[
            "--mc-steps",
            "9007199254740992",
            "--local-evals",
            "9007199254740992",
        ],
    ] {
        assert_eq!(
            screen(&good, &out_dir, extra).status.code(),
            Some(2),
            "{extra:?}"
        );
        assert!(!out_dir.exists(), "{extra:?}");
    }
    assert_eq!(bin(&["screen", "--out-dir", "x"]).status.code(), Some(2));
    let missing = dir.join("nope.json");
    assert_eq!(
        screen(missing.to_str().unwrap(), &out_dir, &FAST)
            .status
            .code(),
        Some(1)
    );
    // CUDA failure is explicit and never falls back to the CPU.
    let bad_device = screen(
        &good,
        &out_dir,
        &["--backend", "cuda", "--device-ordinal", "9999"],
    );
    assert_eq!(bad_device.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_device.stderr).contains("CPU fallback is disabled"));
    assert!(!out_dir.join("batch_summary.tsv").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_screen_four_complexes_with_cached_device_grids() {
    let dir = scratch("gpu");
    let manifest = write_manifest(
        &dir,
        &[
            task("3ptb-a", "3ptb", ""),
            task("1stp", "1stp", ""),
            task("1hsg", "1hsg", ""),
            task("10gs", "10gs", ""),
            task("3ptb-b", "3ptb", r#", "seed": 6"#),
        ],
    );
    for (scoring, optimizer) in [("vina", "opt00"), ("vinardo", "opt02")] {
        let out_dir = dir.join(format!("out-{scoring}"));
        let output = screen(
            &manifest,
            &out_dir,
            &[
                "--backend",
                "cuda",
                "--optimizer",
                optimizer,
                "--scoring",
                scoring,
                "--exhaustiveness",
                "8",
                "--mc-steps",
                "8",
                "--local-evals",
                "128",
                "--num-modes",
                "5",
                "--spacing",
                "0.5",
            ],
        );
        assert!(
            output.status.success(),
            "{scoring}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        eprintln!(
            "GPU screen {scoring}/{optimizer}\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert_eq!(stdout_count(&output, "tasks_completed"), 5);
        assert_eq!(stdout_count(&output, "grid_cache_misses"), 4);
        assert!(stdout_count(&output, "grid_cache_hits") >= 1);
        for id in ["3ptb-a", "1stp", "1hsg", "10gs", "3ptb-b"] {
            assert_task_artifacts(&out_dir, id);
            let manifest =
                fs::read_to_string(out_dir.join("tasks").join(id).join("manifest.json")).unwrap();
            assert!(manifest.contains("\"cuda_execution\": {"), "{id}");
            assert!(manifest.contains(&format!("\"scoring_profile\": \"{scoring}\"")));
        }
        let cached = fs::read_to_string(out_dir.join("tasks/3ptb-b/manifest.json")).unwrap();
        assert!(cached.contains("\"grid_cache\": \"hit\""));
        assert_eq!(manifest_grid_build_ms(&cached), 0.0);
        assert!(cached.contains("\"grid_kernel_ms\": 0.000"));
        let rows = summary_rows(&out_dir);
        assert!(rows
            .iter()
            .all(|r| r["best_reported_score"].parse::<f64>().is_ok()));
        let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
        assert!(batch.contains("\"stage_timing_ms\": {"));
        for bucket in ["le16_t0-2", "17-32_t3-7", "33-64_t8-15", "33-64_t16+"] {
            assert!(
                batch.contains(&format!("\"bucket\": \"{bucket}\"")),
                "missing bucket {bucket} in {scoring} batch_manifest.json"
            );
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("cuda_kernel_ms_total = "), "{stdout}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_multi_complex_buckets_preserve_scientific_effort() {
    let dir = scratch("buckets");
    let manifest = write_manifest(
        &dir,
        &[
            task("p1", "3ptb", r#", "seed": 11"#),
            task("s1", "1stp", r#", "seed": 11"#),
            task("h1", "1hsg", r#", "seed": 11"#),
            task("g1", "10gs", r#", "seed": 11"#),
            task("p2", "3ptb", r#", "seed": 12"#),
        ],
    );
    let out_dir = dir.join("out");
    let output = screen(&manifest, &out_dir, &FAST);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    for bucket in ["le16_t0-2", "17-32_t3-7", "33-64_t8-15", "33-64_t16+"] {
        assert!(
            batch.contains(&format!("\"bucket\": \"{bucket}\"")),
            "missing bucket {bucket}"
        );
    }
    assert!(batch.contains("\"grid_cache_hits\": 1, \"grid_cache_misses\": 1"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cuda_local_evals_above_u32_is_rejected_before_execution() {
    let dir = scratch("cuda-local-evals");
    let out_dir = dir.join("out");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let output = screen(
        &manifest,
        &out_dir,
        &["--backend", "cuda", "--local-evals", "4294967296"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("local_evals"));
    assert!(!out_dir.exists());

    let manifest = write_manifest(&dir, &[task("a", "3ptb", r#", "local_evals": 4294967296"#)]);
    let output = screen(&manifest, &out_dir, &["--backend", "cuda"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("local_evals"));
    assert!(!out_dir.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_validates_device_ordinals_before_running_anything() {
    let dir = scratch("device-ordinals");
    let out_dir = dir.join("out");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    for (extra, code, needle) in [
        (&["--devices", "0,0"][..], 2, "duplicate"),
        (&["--devices", "-1"], 2, "negative"),
        (&["--devices", "0,-2"], 2, "negative"),
        (&["--devices", ""], 2, "comma-separated integers"),
        (&["--devices", "0,,1"], 2, "comma-separated integers"),
        (&["--devices", "a"], 2, "comma-separated integers"),
        (&["--devices", "99999999999"], 2, "comma-separated integers"),
        (
            &["--devices", "0", "--device-ordinal", "0"],
            2,
            "mutually exclusive",
        ),
        (&["--devices"], 2, "missing value"),
        // Valid list but not a CUDA run: rejected rather than ignored.
        (&["--devices", "0"], 2, "only to --backend cuda"),
    ] {
        let mut args = vec!["--seed", "1"];
        args.extend_from_slice(extra);
        let output = screen(&manifest, &out_dir, &args);
        assert_eq!(output.status.code(), Some(code), "{extra:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(needle),
            "{extra:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!out_dir.exists(), "{extra:?} must not create outputs");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multi_device_execution_errors_come_after_every_usage_error() {
    let dir = scratch("device-ordinals-order");
    let out_dir = dir.join("out");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let run = |args: &[&str]| {
        let mut full = vec!["screen"];
        full.extend_from_slice(args);
        let output = bin(&full);
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };
    let out = out_dir.to_str().unwrap();
    let man = manifest.as_str();
    for (args, needle) in [
        (
            vec!["--backend", "cuda", "--devices", "0,999", "--out-dir", out],
            "--manifest",
        ),
        (
            vec!["--backend", "cuda", "--devices", "0,999", "--manifest", man],
            "--out-dir",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--devices",
                "0,999",
                "--manifest",
                man,
                "--out-dir",
                out,
                "--optimizer",
                "nope",
            ],
            "--optimizer",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--devices",
                "0,999",
                "--manifest",
                man,
                "--out-dir",
                out,
                "--local-evals",
                "0",
            ],
            "--local-evals",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--devices",
                "0,999",
                "--manifest",
                man,
                "--out-dir",
                out,
                "--bogus",
                "1",
            ],
            "unknown option",
        ),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains(needle), "{args:?}: {stderr}");
    }
    let (code, stderr) = run(&[
        "--backend",
        "cuda",
        "--devices",
        "0,999",
        "--manifest",
        man,
        "--out-dir",
        out,
    ]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(
        stderr.contains("not visible") || stderr.contains("device discovery failed"),
        "{stderr}"
    );
    assert!(!out_dir.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multi_device_execution_errors_follow_manifest_and_effort_validation() {
    let dir = scratch("device-ordinals-effort");
    let out_dir = dir.join("out");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let output = screen(
        &manifest,
        &out_dir,
        &[
            "--backend",
            "cuda",
            "--devices",
            "0,999",
            "--local-evals",
            "4294967296",
        ],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("local_evals"));
    let bad_manifest = write_manifest(&dir, &[task("a", "3ptb", r#", "local_evals": 4294967296"#)]);
    let output = screen(
        &bad_manifest,
        &out_dir,
        &["--backend", "cuda", "--devices", "0,999"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(!out_dir.exists());
    // A fully valid invocation reaches CUDA ordinal discovery (exit 1, never CPU).
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let output = screen(
        &manifest,
        &out_dir,
        &["--backend", "cuda", "--devices", "0,999"],
    );
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("not visible") || stderr.contains("device discovery failed"),
        "{stderr}"
    );
    assert!(!out_dir.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_prefetch_preserves_task_results_and_reports_resolved_budgets() {
    let dir = scratch("prefetch");
    let manifest = write_manifest(
        &dir,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
            task("c", "3ptb", r#", "seed": 3"#),
        ],
    );
    let serial = dir.join("serial");
    let overlapped = dir.join("overlapped");
    let a = screen(&manifest, &serial, &FAST);
    let b = screen(
        &manifest,
        &overlapped,
        &[
            &FAST[..],
            &[
                "--prep-prefetch",
                "--max-inflight",
                "1",
                "--host-budget-mib",
                "512",
                "--device-budget-mib",
                "1024",
            ],
        ]
        .concat(),
    );
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    assert_eq!(stdout_count(&b, "tasks_completed"), 3);
    for id in ["a", "b", "c"] {
        let relative = format!("tasks/{id}/poses.pdbqt");
        assert_eq!(
            fs::read(serial.join(&relative)).unwrap(),
            fs::read(overlapped.join(relative)).unwrap()
        );
    }
    let report = fs::read_to_string(overlapped.join("batch_manifest.json")).unwrap();
    assert!(report.contains("\"prep_prefetch\": true"));
    assert!(report.contains("\"host_budget_bytes\": 536870912"));
    assert!(report.contains("\"device_budget_bytes\": 1073741824"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn device_list_validation_is_independent_of_cuda_availability() {
    let dir = scratch("device-options");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    for options in [
        vec!["--devices", "0,1"],
        vec!["--backend", "cuda", "--devices", "0,0"],
        vec!["--backend", "cuda", "--devices", "0,"],
        vec!["--backend", "cuda", "--devices", "-1,0"],
        vec![
            "--backend",
            "cuda",
            "--devices",
            "0,1",
            "--device-ordinal",
            "0",
        ],
    ] {
        let output = screen(&manifest, &dir.join("out"), &options);
        assert_eq!(output.status.code(), Some(2));
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[ignore = "requires two visible NVIDIA CUDA devices"]
fn live_two_device_screen_preserves_task_identity() {
    let dir = scratch("two-devices");
    let manifest = write_manifest(
        &dir,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
            task("c", "3ptb", r#", "seed": 3"#),
            task("d", "3ptb", r#", "seed": 4"#),
        ],
    );
    let out = dir.join("out");
    let output = screen(
        &manifest,
        &out,
        &[
            &FAST[..],
            &["--backend", "cuda", "--devices", "0,1", "--prep-prefetch"],
        ]
        .concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 4);
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"device_ordinals\": [0, 1]"));
    assert!(batch.contains("\"device_ordinal\": 0"));
    assert!(batch.contains("\"device_ordinal\": 1"));
    for id in ["a", "b", "c", "d"] {
        assert_task_artifacts(&out, id);
    }
    let dynamic = dir.join("dynamic");
    let output = screen(
        &manifest,
        &dynamic,
        &[
            &FAST[..],
            &[
                "--backend",
                "cuda",
                "--devices",
                "0,1",
                "--device-schedule",
                "dynamic",
                "--max-inflight",
                "1",
                "--prep-prefetch",
            ],
        ]
        .concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let batch = fs::read_to_string(dynamic.join("batch_manifest.json")).unwrap();
    assert!(batch.contains(r#""routing": "dynamic-work-queue""#));
    let rows = summary_rows(&dynamic);
    assert_eq!(rows.len(), 4);
    // Compare on the actual ordinal for each task. Different GPU models can
    // legitimately produce different floating-point trajectories.
    for ordinal in ["0", "1"] {
        let single = dir.join(format!("ordinal-{ordinal}"));
        let output = screen(
            &manifest,
            &single,
            &[
                &FAST[..],
                &[
                    "--backend",
                    "cuda",
                    "--device-ordinal",
                    ordinal,
                    "--max-inflight",
                    "1",
                ],
            ]
            .concat(),
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for (row, id) in rows.iter().zip(["a", "b", "c", "d"]) {
            assert_eq!(row["task_id"], id);
            let task_dir = Path::new("tasks").join(id);
            let run = fs::read_to_string(dynamic.join(&task_dir).join("manifest.json")).unwrap();
            let assigned = manifest_ms(&run, "device_ordinal");
            assert!(
                assigned == 0.0 || assigned == 1.0,
                "invalid ordinal {assigned}"
            );
            if assigned != ordinal.parse::<f64>().unwrap() {
                continue;
            }
            for name in ["scores.tsv", "poses.pdbqt", "poses.sdf"] {
                let path = task_dir.join(name);
                assert_eq!(
                    fs::read(dynamic.join(&path)).unwrap(),
                    fs::read(single.join(&path)).unwrap()
                );
            }
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn output_worker_drains_before_batch_publication() {
    let dir = scratch("output-worker");
    let manifest = write_manifest(
        &dir,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
            task("c", "3ptb", r#", "seed": 3"#),
        ],
    );
    let out = dir.join("out");
    let output = screen(
        &manifest,
        &out,
        &[
            &FAST[..],
            &["--prep-prefetch", "--output-worker", "--max-inflight", "2"],
        ]
        .concat(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"output_worker\": true"));
    assert!(batch.contains("\"pipeline_drained\": true"));
    assert!(batch.contains("\"credits_released\": true"));
    for id in ["a", "b", "c"] {
        assert_task_artifacts(&out, id);
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn failed_preparation_under_output_worker_backpressure_keeps_batch_files() {
    let dir = scratch("prep-backpressure");
    let missing = |id: &str| {
        format!(
            r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
            complex_file("3ptb", "no-such-receptor.fdmol"),
            complex_file("3ptb", "ligand.fdmol"),
            complex_file("3ptb", "box.json"),
        )
    };
    let manifest = write_manifest(
        &dir,
        &[
            task("good-1", "3ptb", ""),
            missing("bad-1"),
            missing("bad-2"),
            task("good-2", "3ptb", r#", "seed": 9"#),
            missing("bad-3"),
        ],
    );
    let out = dir.join("out");
    let output = screen(
        &manifest,
        &out,
        &[
            &FAST[..],
            &["--prep-prefetch", "--output-worker", "--max-inflight", "2"],
        ]
        .concat(),
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 2);
    assert_eq!(stdout_count(&output, "tasks_failed"), 3);
    let rows = summary_rows(&out);
    assert_eq!(rows.len(), 5);
    for id in ["bad-1", "bad-2", "bad-3"] {
        let row = rows.iter().find(|r| r["task_id"] == id).unwrap();
        assert_eq!(row["failure_kind"], "preparation");
    }
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"credits_released\": true"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn cpu_manifest_reports_no_cuda_devices() {
    let dir = scratch("cpu-devices");
    let manifest = write_manifest(&dir, &[task("a", "3ptb", "")]);
    let out = dir.join("out");
    let output = screen(&manifest, &out, &FAST);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"devices\": 0,"), "{batch}");
    assert!(batch.contains("\"device_ordinals\": [],"), "{batch}");
    assert!(batch.contains("\"routing\": \"cpu\""), "{batch}");
    assert!(batch.contains("\"cuda_kernels\": \"none\""), "{batch}");
    assert!(!batch.contains("\"ptx_source\""), "{batch}");
    let task = fs::read_to_string(out.join("tasks/a/manifest.json")).unwrap();
    assert!(!task.contains("\"cuda_kernels\""), "{task}");
    assert!(task.contains("\"cuda_execution\": null"), "{task}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn resident_mc_screen_options_validate_before_io() {
    let help = bin(&["--help"]);
    assert!(!String::from_utf8_lossy(&help.stdout).contains("--resident-mc"));
    for (args, expected) in [
        (
            vec![
                "screen",
                "--manifest",
                "/missing",
                "--out-dir",
                "/missing",
                "--backend",
                "cpu",
                "--resident-mc",
            ],
            "requires --backend cuda",
        ),
        (
            vec![
                "screen",
                "--manifest",
                "/missing",
                "--out-dir",
                "/missing",
                "--backend",
                "cuda",
                "--optimizer",
                "opt02",
                "--resident-mc",
            ],
            "supports only --optimizer opt00 or opt01",
        ),
        (
            vec![
                "screen",
                "--manifest",
                "/missing",
                "--out-dir",
                "/missing",
                "--backend",
                "cuda",
                "--resident-mc",
                "--mc-steps",
                "4294967295",
            ],
            "u32 device limit",
        ),
    ] {
        let output = bin(&args);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
}

#[test]
fn cuda_grid_key_uses_bundled_rust_ptx_digest() {
    let grid = fd_cuda::multi_gpu::GridKey::new("same", fd_cuda::CudaScoringProfile::Vina);
    assert_eq!(grid.kernel_impl, "rust");
    assert_eq!(grid.ptx_sha256, fd_cuda::grid_ptx_sha256());
    let mut changed_ptx = grid.clone();
    let first_hex = if grid.ptx_sha256.starts_with('0') {
        "1"
    } else {
        "0"
    };
    changed_ptx.ptx_sha256.replace_range(..1, first_hex);
    assert_ne!(changed_ptx, grid);
}

#[test]
fn resident_mc_rejects_manifest_budget_override() {
    let dir = scratch("resident-budget");
    let manifest = write_manifest(
        &dir,
        &[task("large", "3ptb", r#", "mc_steps": 4294967295"#)],
    );
    let output = screen(
        &manifest,
        &dir.join("out"),
        &["--backend", "cuda", "--resident-mc"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("u32 device limit"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_screen_four_complexes_resident_mc_with_cached_device_grids() {
    let dir = scratch("gpu-resident");
    let manifest = write_manifest(
        &dir,
        &[
            task("3ptb-a", "3ptb", ""),
            task("1stp", "1stp", ""),
            task("1hsg", "1hsg", ""),
            task("10gs", "10gs", ""),
            task("3ptb-b", "3ptb", r#", "seed": 6"#),
        ],
    );
    let out = dir.join("out");
    let output = screen(
        &manifest,
        &out,
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--overwrite",
            "--exhaustiveness",
            "8",
            "--mc-steps",
            "8",
            "--local-evals",
            "128",
            "--num-modes",
            "5",
            "--spacing",
            "0.5",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 5);
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 4);
    assert!(stdout_count(&output, "grid_cache_hits") >= 1);
    for id in ["3ptb-a", "1stp", "1hsg", "10gs", "3ptb-b"] {
        assert_task_artifacts(&out, id);
        let text = fs::read_to_string(out.join("tasks").join(id).join("manifest.json")).unwrap();
        assert!(text.contains("\"ptx_source\": \"rust-bundled\""), "{id}");
        assert!(text.contains("\"cuda_kernels\": \"rust\""), "{id}");
    }
    let batch_manifest = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch_manifest.contains("\"resident_mc\": true"));
    assert!(batch_manifest.contains("\"cuda_kernels\": \"rust\""));
    assert!(batch_manifest.contains("\"ptx_source\": \"rust-bundled\""));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_homogeneous_batch_packed_matches_sequential() {
    for (label, extra) in [("host", &[][..]), ("resident", &["--resident-mc"][..])] {
        let dir = scratch(&format!("gpu-homo-{label}"));
        let tasks: Vec<String> = (100u64..116)
            .map(|s| task(&format!("3ptb-{s}"), "3ptb", &format!(r#", "seed": {s}"#)))
            .collect();
        let manifest = write_manifest(&dir, &tasks);

        let common = [
            "--backend",
            "cuda",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "6",
            "--local-evals",
            "64",
            "--num-modes",
            "5",
            "--spacing",
            "0.5",
        ];

        let out_seq = dir.join("out-seq");
        let mut seq_args = common.to_vec();
        seq_args.extend_from_slice(extra);
        seq_args.extend_from_slice(&["--max-inflight", "1"]);
        let seq_out = screen(&manifest, &out_seq, &seq_args);
        assert!(
            seq_out.status.success(),
            "seq {label}: {}",
            String::from_utf8_lossy(&seq_out.stderr)
        );
        assert_eq!(stdout_count(&seq_out, "tasks_completed"), 16);
        assert_eq!(stdout_count(&seq_out, "packed_tasks"), 0);

        let out_packed = dir.join("out-packed");
        let mut packed_args = common.to_vec();
        packed_args.extend_from_slice(extra);
        packed_args.extend_from_slice(&["--max-inflight", "16"]);
        let packed_out = screen(&manifest, &out_packed, &packed_args);
        assert!(
            packed_out.status.success(),
            "packed {label}: {}",
            String::from_utf8_lossy(&packed_out.stderr)
        );
        assert_eq!(stdout_count(&packed_out, "tasks_completed"), 16);
        assert_eq!(stdout_count(&packed_out, "packed_tasks"), 16);
        assert!(stdout_count(&packed_out, "packed_launches") >= 1);

        let seq_rows = summary_rows(&out_seq);
        let packed_rows = summary_rows(&out_packed);
        assert_eq!(seq_rows.len(), 16);
        assert_eq!(packed_rows.len(), 16);
        for (a, b) in seq_rows.iter().zip(&packed_rows) {
            assert_eq!(a["task_id"], b["task_id"]);
            assert_eq!(a["best_reported_score"], b["best_reported_score"]);
            assert_eq!(a["total_evaluations"], b["total_evaluations"]);
            assert_eq!(a["modes_written"], b["modes_written"]);
        }
        let batch = fs::read_to_string(out_packed.join("batch_manifest.json")).unwrap();
        assert!(batch.contains("\"cuda_kernels\": \"rust\""), "{label}");
        assert!(
            batch.contains("\"ptx_source\": \"rust-bundled\""),
            "{label}"
        );
        let task = fs::read_to_string(out_packed.join("tasks/3ptb-100/manifest.json")).unwrap();
        assert!(task.contains("\"cuda_kernels\": \"rust\""), "{label}");
        assert!(task.contains("\"ptx_source\": \"rust-bundled\""), "{label}");

        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn screen_auto_budget_scales_per_ligand_in_manifest() {
    let dir = scratch("cpu-auto-screen");
    let manifest = write_manifest(
        &dir,
        &[
            task(
                "t_3ptb",
                "3ptb",
                r#", "mc_steps": "auto", "local_evals": "auto""#,
            ),
            task(
                "t_1stp",
                "1stp",
                r#", "mc_steps": "auto", "local_evals": "auto""#,
            ),
        ],
    );
    let out_dir = dir.join("out");
    let out = screen(
        &manifest,
        &out_dir,
        &[
            "--backend",
            "cpu",
            "--cpu-threads",
            "4",
            "--exhaustiveness",
            "1",
            "--spacing",
            "0.5",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout_count(&out, "tasks_completed"), 2);

    let m_3ptb = fs::read_to_string(out_dir.join("tasks/t_3ptb/manifest.json")).unwrap();
    assert!(
        m_3ptb.contains("\"mc_proposals_requested\": 45"),
        "{m_3ptb}"
    );
    assert!(
        m_3ptb.contains("\"local_max_evaluations\": 128"),
        "{m_3ptb}"
    );

    let m_1stp = fs::read_to_string(out_dir.join("tasks/t_1stp/manifest.json")).unwrap();
    assert!(
        m_1stp.contains("\"mc_proposals_requested\": 112"),
        "{m_1stp}"
    );
    assert!(
        m_1stp.contains("\"local_max_evaluations\": 192"),
        "{m_1stp}"
    );

    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_concurrent_distinct_ligands_resident_mc_matches_sequential() {
    let dir = scratch("gpu-concurrent-distinct");
    let manifest = write_manifest(
        &dir,
        &[
            task("3ptb", "3ptb", r#", "seed": 42"#),
            task("1stp", "1stp", r#", "seed": 43"#),
            task("10gs", "10gs", r#", "seed": 44"#),
            task("1hsg", "1hsg", r#", "seed": 45"#),
        ],
    );
    let common = [
        "--backend",
        "cuda",
        "--resident-mc",
        "--exhaustiveness",
        "8",
        "--mc-steps",
        "6",
        "--local-evals",
        "128",
        "--num-modes",
        "5",
        "--spacing",
        "0.5",
        "--grid-cache-entries",
        "4",
    ];

    let out_seq = dir.join("out-seq");
    let mut seq_args = common.to_vec();
    seq_args.extend_from_slice(&["--max-inflight", "1"]);
    let seq_out = screen(&manifest, &out_seq, &seq_args);
    assert!(
        seq_out.status.success(),
        "seq: {}",
        String::from_utf8_lossy(&seq_out.stderr)
    );
    assert_eq!(stdout_count(&seq_out, "tasks_completed"), 4);
    assert_eq!(stdout_count(&seq_out, "packed_tasks"), 0);

    let out_conc = dir.join("out-conc");
    let mut conc_args = common.to_vec();
    conc_args.extend_from_slice(&["--max-inflight", "4"]);
    let conc_out = screen(&manifest, &out_conc, &conc_args);
    assert!(
        conc_out.status.success(),
        "conc: {}",
        String::from_utf8_lossy(&conc_out.stderr)
    );
    assert_eq!(stdout_count(&conc_out, "tasks_completed"), 4);
    assert_eq!(stdout_count(&conc_out, "packed_tasks"), 4);
    assert!(stdout_count(&conc_out, "packed_launches") >= 1);

    let seq_rows = summary_rows(&out_seq);
    let conc_rows = summary_rows(&out_conc);
    assert_eq!(seq_rows.len(), 4);
    assert_eq!(conc_rows.len(), 4);
    for (a, b) in seq_rows.iter().zip(&conc_rows) {
        assert_eq!(a["task_id"], b["task_id"]);
        assert_eq!(a["best_reported_score"], b["best_reported_score"]);
        assert_eq!(a["total_evaluations"], b["total_evaluations"]);
        assert_eq!(a["modes_written"], b["modes_written"]);
    }

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_screen_records_search_strategy_and_symmetry_rmsd() {
    let dir = scratch("cpu-lga-sym");
    let manifest = write_manifest(
        &dir,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
        ],
    );
    let out_dir = dir.join("out");
    let out = screen(
        &manifest,
        &out_dir,
        &[
            &FAST[..],
            &["--search-strategy", "lga", "--rmsd-metric", "symmetry"],
        ]
        .concat(),
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("search_strategy = lga@1"));
    assert!(stdout.contains("rmsd_metric = symmetry"));
    let batch_manifest = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    assert!(batch_manifest.contains("\"search_strategy\": \"lga@1\""));
    assert!(batch_manifest.contains("\"rmsd_metric\": \"symmetry\""));
    let task_a = fs::read_to_string(out_dir.join("tasks/a/manifest.json")).unwrap();
    assert!(task_a.contains("\"search_strategy\": \"lga@1\""));
    assert!(task_a.contains("\"rmsd_metric\": \"symmetry\""));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_refine_direct_applies_and_validates_flags() {
    let dir = scratch("refine");
    let manifest = write_manifest(&dir, &[task("a", "1stp", r#", "seed": 5"#)]);
    let out = dir.join("out");
    let refined = screen(
        &manifest,
        &out,
        &[
            &FAST[..],
            &["--refine-direct", "rescore", "--refine-top-k", "2"],
        ]
        .concat(),
    );
    assert!(
        refined.status.success(),
        "{}",
        String::from_utf8_lossy(&refined.stderr)
    );
    let task_manifest = fs::read_to_string(out.join("tasks/a/manifest.json")).unwrap();
    assert!(task_manifest.contains("\"refine_direct\": \"rescore\""));
    assert!(task_manifest.contains("\"refine_top_k\": 2"));
    // WS17: additive geometry summary beside the per-pose records.
    assert!(task_manifest.contains("\"pose_geometry\": {"));
    assert!(task_manifest.contains("\"poses_valid\":"));
    // Refinement accounting is separate from search and write time.
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    let task_field = |key: &str| -> f64 {
        batch
            .split("\"task_id\": \"a\"")
            .nth(1)
            .and_then(|rest| rest.split(&format!("\"{key}\": ")).nth(1))
            .and_then(|rest| rest.split([',', ' ']).next())
            .unwrap_or_else(|| panic!("missing task field {key}"))
            .parse()
            .unwrap()
    };
    let direct_evals = task_field("direct_refine_evaluations");
    let refine_ms = task_field("refine_direct_ms");
    let (search_ms, write_ms, total_ms) = (
        task_field("search_ms"),
        task_field("write_ms"),
        task_field("total_ms"),
    );
    assert!(direct_evals >= 1.0, "rescore evaluates at least one pose");
    assert!(refine_ms > 0.0);
    // `total_evaluations` keeps meaning search evaluations only.
    assert!(task_field("total_evaluations") >= 1.0);
    let phases =
        task_field("prepare_ms") + task_field("grid_build_ms") + search_ms + refine_ms + write_ms;
    assert!(
        (phases - total_ms).abs() < 0.01 * total_ms.max(1.0) + 0.01,
        "phases {phases} vs total {total_ms}"
    );
    assert!(batch.contains("\"refine_direct_ms_total\":"));
    assert!(batch.contains("\"direct_refine_evaluations\": "));
    let scores = fs::read_to_string(out.join("tasks/a/scores.tsv")).unwrap();
    assert!(scores.contains("direct_reported_score"), "{scores}");
    assert!(scores.lines().count() <= 3, "top-k 2 plus header: {scores}");

    let plain = dir.join("plain");
    let baseline = screen(&manifest, &plain, &FAST);
    assert!(baseline.status.success());
    let plain_scores = fs::read_to_string(plain.join("tasks/a/scores.tsv")).unwrap();
    let plain_batch = fs::read_to_string(plain.join("batch_manifest.json")).unwrap();
    assert!(plain_batch.contains("\"refine_direct_ms\": 0.000"));
    assert!(plain_batch.contains("\"direct_refine_evaluations\": 0"));
    assert!(!plain_scores.contains("direct_reported_score"));

    let bad = dir.join("bad");
    let no_mode = screen(&manifest, &bad, &["--refine-top-k", "2"]);
    assert_eq!(no_mode.status.code(), Some(2));
    let bad_mode = screen(&manifest, &bad, &["--refine-direct", "everything"]);
    assert_eq!(bad_mode.status.code(), Some(2));
    assert!(!bad.exists());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn ragged_mc_rejects_incompatible_search_before_opening_manifest() {
    let cases: &[&[&str]] = &[
        &["--backend", "cpu"],
        &["--backend", "cuda", "--cuda-mapping", "block"],
        &["--backend", "cuda", "--optimizer", "opt01"],
        &["--backend", "cuda", "--search-strategy", "lga"],
        &["--backend", "cuda", "--cuda-mapping", "warp"],
    ];
    for flags in cases {
        let args = [
            &[
                "screen",
                "--manifest",
                "unused",
                "--out-dir",
                "unused",
                "--ragged-mc",
            ][..],
            flags,
        ]
        .concat();
        let output = bin(&args);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("--ragged-mc"));
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_ragged_mc_matches_solo_thread_bfgs() {
    let dir = scratch("gpu-ragged-mc");
    let manifest = write_manifest(
        &dir,
        &[
            task(
                "short",
                "3ptb",
                r#", "seed": 41, "mc_steps": 2, "local_evals": 32"#,
            ),
            // Different geometry and different chain/local/proposal budgets, same receptor frame.
            task(
                "long",
                "1stp",
                r#", "seed": 42, "exhaustiveness": 5, "mc_steps": 5, "local_evals": 64"#,
            )
            .replace(
                &complex_file("1stp", "receptor.fdmol"),
                &complex_file("3ptb", "receptor.fdmol"),
            )
            .replace(
                &complex_file("1stp", "box.json"),
                &complex_file("3ptb", "box.json"),
            ),
        ],
    );
    for (label, flags) in [
        ("host", &["--cuda-mapping", "thread"][..]),
        (
            "resident-bfgs",
            &["--resident-mc", "--optimizer", "opt00"][..],
        ),
        (
            "resident-lbfgs",
            &["--resident-mc", "--optimizer", "opt01"][..],
        ),
    ] {
        let common = [&["--backend", "cuda", "--spacing", "0.5"][..], flags].concat();
        let solo = dir.join(format!("solo-{label}"));
        let batch = dir.join(format!("mixed-{label}"));
        let baseline = screen(
            &manifest,
            &solo,
            &[&common[..], &["--max-inflight", "1"]].concat(),
        );
        assert!(
            baseline.status.success(),
            "{}",
            String::from_utf8_lossy(&baseline.stderr)
        );
        let mixed = screen(
            &manifest,
            &batch,
            &[&common[..], &["--max-inflight", "2", "--ragged-mc"]].concat(),
        );
        assert!(
            mixed.status.success(),
            "{}",
            String::from_utf8_lossy(&mixed.stderr)
        );
        assert_eq!(stdout_count(&mixed, "grid_cache_misses"), 1);
        assert!(stdout_count(&mixed, "packed_launches") >= 2);
        assert_eq!(stdout_count(&mixed, "packed_tasks"), 2);
        for (a, b) in summary_rows(&solo).iter().zip(summary_rows(&batch)) {
            for field in [
                "task_id",
                "best_reported_score",
                "total_evaluations",
                "modes_written",
            ] {
                assert_eq!(a[field], b[field], "{field}");
            }
            for artifact in ["scores.tsv", "poses.sdf", "poses.pdbqt"] {
                let path = Path::new("tasks").join(&a["task_id"]).join(artifact);
                assert_eq!(
                    fs::read(solo.join(&path)).unwrap(),
                    fs::read(batch.join(path)).unwrap(),
                    "{artifact}"
                );
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_resident_ragged_matches_solo_and_homogeneous_with_tail() {
    let dir = scratch("gpu-resident-ragged-tail");
    let ids = ["short", "short-alias", "long"];
    let seeds = [41, 43, 42];
    let tasks = [
        task(
            ids[0],
            "3ptb",
            r#", "seed": 41, "mc_steps": 2, "local_evals": 32"#,
        ),
        task(
            ids[1],
            "3ptb",
            r#", "seed": 43, "mc_steps": 2, "local_evals": 32"#,
        ),
        task(
            ids[2],
            "1stp",
            r#", "seed": 42, "exhaustiveness": 5, "mc_steps": 5, "local_evals": 64"#,
        )
        .replace(
            &complex_file("1stp", "receptor.fdmol"),
            &complex_file("3ptb", "receptor.fdmol"),
        )
        .replace(
            &complex_file("1stp", "box.json"),
            &complex_file("3ptb", "box.json"),
        ),
    ];
    let baseline = dir.join("solo");
    for (label, order, width, ragged) in [
        ("solo", [0, 1, 2], "1", false),
        ("homogeneous", [0, 1, 2], "2", false),
        ("ragged", [0, 2, 1], "2", true),
    ] {
        let manifest = write_manifest(&dir, &order.map(|i| tasks[i].clone()));
        let out_dir = dir.join(label);
        let mut flags = vec![
            "--backend",
            "cuda",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--cuda-mapping",
            "warp",
            "--exhaustiveness",
            "3",
            "--num-modes",
            "3",
            "--spacing",
            "0.5",
            "--max-inflight",
            width,
        ];
        if ragged {
            flags.push("--ragged-mc");
        }
        let output = screen(&manifest, &out_dir, &flags);
        assert!(
            output.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout_count(&output, "grid_cache_misses"), 1, "{label}");
        assert_eq!(
            stdout_count(&output, "batches_dispatched"),
            if width == "1" { 3 } else { 2 },
            "{label}"
        );
        let packed = stdout_count(&output, "packed_launches");
        assert_eq!(packed > 0, width == "2", "{label}");
        if ragged {
            assert_eq!(stdout_count(&output, "packed_tasks"), 2);
        }

        let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
        let batch_stats = batch
            .lines()
            .find(|line| line.trim_start().starts_with(r#""batches":"#))
            .unwrap();
        assert!(batch_stats.contains(&format!(r#""max_tasks": {width},"#)));
        assert!(batch_stats.contains(&format!(
            r#""ragged_packed_launches": {} }}"#,
            if ragged { packed } else { 0 }
        )));
        let receipts: Vec<_> = batch
            .lines()
            .filter(|line| line.trim_start().starts_with(r#"{ "task_id":"#))
            .collect();
        let rows = summary_rows(&out_dir);
        let baseline_rows = (label != "solo").then(|| summary_rows(&baseline));
        assert_eq!(rows.len(), ids.len(), "{label}");
        assert_eq!(receipts.len(), ids.len(), "{label}");
        for (position, i) in order.into_iter().enumerate() {
            let id = ids[i];
            let row = &rows[position];
            let receipt = receipts[position];
            assert_eq!(row["task_id"], id, "{label}");
            assert_eq!(row["status"], "completed", "{label}/{id}");
            for field in [
                format!(r#""task_id": "{id}","#),
                format!(r#""seed": {},"#, seeds[i]),
                r#""status": "completed","#.to_owned(),
                r#""attempts": 1,"#.to_owned(),
                r#""evaluations_complete": true,"#.to_owned(),
            ] {
                assert!(receipt.contains(&field), "{label}/{id}: {field}");
            }
            let task_path = Path::new("tasks").join(id);
            let task_dir = out_dir.join(&task_path);
            let manifest = fs::read_to_string(task_dir.join("manifest.json")).unwrap();
            let mapping = if ragged {
                "ragged-warp-per-chain"
            } else {
                "warp-per-chain"
            };
            assert!(
                manifest.contains(&format!(r#""kernel_mapping": "{mapping}""#)),
                "{label}/{id}"
            );
            let Some(baseline_rows) = &baseline_rows else {
                continue;
            };
            assert_resident_screen_task_parity(
                &baseline.join(task_path),
                &task_dir,
                &baseline_rows[i],
                row,
                label,
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

fn assert_resident_screen_task_parity(
    solo: &Path,
    batched: &Path,
    solo_row: &std::collections::BTreeMap<String, String>,
    row: &std::collections::BTreeMap<String, String>,
    label: &str,
) {
    let id = &row["task_id"];
    for field in [
        "status",
        "failure_kind",
        "best_reported_score",
        "total_evaluations",
        "modes_written",
    ] {
        assert_eq!(row[field], solo_row[field], "{label}/{id}: {field}");
    }
    fn effort(manifest: &str) -> &str {
        manifest
            .split_once(r#""effort": {"#)
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0
    }
    let solo_manifest = fs::read_to_string(solo.join("manifest.json")).unwrap();
    let batch_manifest = fs::read_to_string(batched.join("manifest.json")).unwrap();
    assert_eq!(
        effort(&batch_manifest),
        effort(&solo_manifest),
        "{label}/{id}"
    );
    for artifact in ["scores.tsv", "poses.sdf", "poses.pdbqt"] {
        assert_eq!(
            fs::read(batched.join(artifact)).unwrap(),
            fs::read(solo.join(artifact)).unwrap(),
            "{label}/{id}: {artifact}"
        );
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_resident_ragged_widths_preserve_terminal_ledger() {
    // Reuse two prepared ligand layouts and small search budgets. A common
    // 257-task manifest leaves work after a full window at each mixed width.
    const TASKS: usize = 257;
    let dir = scratch("gpu-resident-ragged-widths");
    let ids: Vec<_> = (0..TASKS).map(|i| format!("task-{i:03}")).collect();
    let tasks: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            if i % 2 == 0 {
                task(
                    id,
                    "3ptb",
                    r#", "seed": 41, "mc_steps": 2, "local_evals": 32"#,
                )
            } else {
                task(
                    id,
                    "1stp",
                    r#", "seed": 42, "exhaustiveness": 5, "mc_steps": 5, "local_evals": 64"#,
                )
                .replace(
                    &complex_file("1stp", "receptor.fdmol"),
                    &complex_file("3ptb", "receptor.fdmol"),
                )
                .replace(
                    &complex_file("1stp", "box.json"),
                    &complex_file("3ptb", "box.json"),
                )
            }
        })
        .collect();
    let solo = dir.join("solo");
    let mut baseline_rows = Vec::new();
    for (label, width, split) in [
        ("solo", 1, false),
        ("mixed-16", 16, false),
        ("mixed-64", 64, false),
        ("mixed-256", 256, false),
        ("mixed-256-device-split", 256, true),
    ] {
        let mut order: Vec<_> = (0..TASKS).collect();
        if split {
            order.reverse();
        }
        let ordered_tasks: Vec<_> = order.iter().map(|&i| tasks[i].clone()).collect();
        let manifest = write_manifest(&dir, &ordered_tasks);
        let out_dir = dir.join(label);
        let width_arg = width.to_string();
        let mut flags = vec![
            "--backend",
            "cuda",
            "--devices",
            "0",
            "--resident-mc",
            "--optimizer",
            "opt00",
            "--cuda-mapping",
            "warp",
            "--exhaustiveness",
            "3",
            "--num-modes",
            "3",
            "--spacing",
            "0.5",
            "--max-inflight",
            &width_arg,
        ];
        if width > 1 {
            flags.push("--ragged-mc");
        }
        if split {
            // Nominal admission charges at least 1 MiB per task in addition
            // to the shared grid, so a ticket cannot hold 128 tasks here.
            flags.extend(["--device-budget-mib", "128"]);
        }
        let output = screen(&manifest, &out_dir, &flags);
        assert!(
            output.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout_count(&output, "tasks_failed"), 0, "{label}");
        assert_eq!(stdout_count(&output, "grid_cache_misses"), 1, "{label}");
        assert_eq!(
            stdout_count(&output, "grid_cache_hits"),
            TASKS - 1,
            "{label}"
        );

        let batches = stdout_count(&output, "batches_dispatched");
        let packed_launches = stdout_count(&output, "packed_launches");
        let packed_tasks = stdout_count(&output, "packed_tasks");
        let batch = fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
        let batch_stats = batch
            .lines()
            .find(|line| line.trim_start().starts_with(r#""batches":"#))
            .unwrap();
        let max_tasks: usize = batch_stats
            .split_once(r#""max_tasks": "#)
            .unwrap()
            .1
            .split_once(',')
            .unwrap()
            .0
            .parse()
            .unwrap();
        eprintln!("{label}: batches={batches}, max_ticket_tasks={max_tasks}, packed_launches={packed_launches}, packed_tasks={packed_tasks}");
        assert!((1..=width).contains(&max_tasks), "{label}: {batch_stats}");
        assert!(
            batches >= TASKS.div_ceil(max_tasks),
            "{label}: {batch_stats}"
        );
        if width == 1 {
            assert_eq!((batches, packed_launches, packed_tasks), (TASKS, 0, 0));
        } else {
            assert!(
                (2..=TASKS).contains(&packed_tasks),
                "{label}: {batch_stats}"
            );
            assert!(packed_launches > 0, "{label}: {batch_stats}");
            assert!(batch_stats.contains(&format!(
                r#""ragged_packed_launches": {packed_launches} }}"#
            )));
        }
        if split {
            assert!(max_tasks < 128, "{label}: {batch_stats}");
            assert!(batches > TASKS.div_ceil(width), "{label}: {batch_stats}");
        }

        let rows = summary_rows(&out_dir);
        assert_eq!(rows.len(), TASKS, "{label}");
        let receipts: Vec<_> = batch
            .lines()
            .filter(|line| line.trim_start().starts_with(r#"{ "task_id":"#))
            .collect();
        assert_eq!(receipts.len(), TASKS, "{label}");
        if width == 1 {
            for key in [r#""ligand_atoms": "#, r#""torsions": "#] {
                let values: Vec<_> = receipts[..2]
                    .iter()
                    .map(|receipt| {
                        receipt
                            .split_once(key)
                            .unwrap()
                            .1
                            .split_once(',')
                            .unwrap()
                            .0
                            .parse::<usize>()
                            .unwrap()
                    })
                    .collect();
                assert_ne!(values[0], values[1], "{key}");
            }
        }
        for ((row, receipt), i) in rows.iter().zip(receipts).zip(order) {
            let id = &ids[i];
            assert_eq!(row["task_id"], *id, "{label}");
            assert_eq!(row["status"], "completed", "{label}/{id}");
            let seed = 41 + i % 2;
            for field in [
                format!(r#""task_id": "{id}","#),
                format!(r#""seed": {seed},"#),
                format!(r#""total_evaluations": {},"#, row["total_evaluations"]),
                r#""status": "completed","#.to_owned(),
                r#""attempts": 1,"#.to_owned(),
                r#""device_ordinal": 0,"#.to_owned(),
                r#""evaluations_complete": true,"#.to_owned(),
            ] {
                assert!(receipt.contains(&field), "{label}/{id}: {field}");
            }
            if width > 1 {
                let task_path = Path::new("tasks").join(id);
                assert_resident_screen_task_parity(
                    &solo.join(&task_path),
                    &out_dir.join(task_path),
                    &baseline_rows[i],
                    row,
                    label,
                );
            }
        }
        if width == 1 {
            baseline_rows = rows;
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_auto_mixed_screen_preserves_solo_identity_and_outputs() {
    let dir = scratch("gpu-auto-mixed");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    // Small fixtures select the solo thread kernel at these per-task chain
    // counts. Only scientific input and ordinary screen capacity differ.
    let sms = fd_cuda::probe_cuda_devices().unwrap()[0].multiprocessor_count;
    let chains = if sms >= 32 { sms + 1 } else { 16384 };
    let manifest = write_manifest(&dir, &["rigid", "one_torsion"].map(|name| format!(
        r#"{{"task_id":"{name}","ligand":"{}/{name}_ligand.fdmol","receptor":"{}/mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#,
        fixture.display(), fixture.display()
    )));
    let chains = chains.to_string();
    let opts = [
        "--backend",
        "cuda",
        "--exhaustiveness",
        &chains,
        "--mc-steps",
        "1",
        "--local-evals",
        "8",
        "--spacing",
        "1.0",
    ];
    for width in ["1", "2"] {
        let result = screen(
            &manifest,
            &dir.join(width),
            &[&opts[..], &["--max-inflight", width]].concat(),
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    for id in ["rigid", "one_torsion"] {
        let relative = Path::new("tasks").join(id);
        let solo = dir.join("1").join(&relative);
        let mixed = dir.join("2").join(&relative);
        let solo_task = fs::read_to_string(solo.join("manifest.json")).unwrap();
        let mixed_task = fs::read_to_string(mixed.join("manifest.json")).unwrap();
        assert!(mixed_task.contains(r#""kernel_mapping": "ragged-thread-per-pose""#));
        assert!(solo_task.contains(r#""kernel_mapping": "thread-per-pose""#));
        for field in ["config_sha256", "total_evaluations"] {
            let prefix = format!(r#""{field}":"#);
            let field_line = |text: &str| {
                text.lines()
                    .find(|l| l.trim().starts_with(&prefix))
                    .unwrap()
                    .trim()
                    .to_owned()
            };
            assert_eq!(
                field_line(&mixed_task),
                field_line(&solo_task),
                "{id}: {field}"
            );
        }
        for artifact in ["scores.tsv", "poses.sdf", "poses.pdbqt"] {
            assert_eq!(
                fs::read(solo.join(artifact)).unwrap(),
                fs::read(mixed.join(artifact)).unwrap()
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn device_diversity_rejects_incompatible_search_before_cuda_discovery() {
    let dir = scratch("population-flags");
    let manifest = write_manifest(&dir, &[task("one", "3ptb", "")]);
    for args in [
        vec!["--device-diversity", "--search-strategy", "csa"],
        vec![
            "--device-diversity",
            "--backend",
            "cuda",
            "--search-strategy",
            "mc",
        ],
        vec![
            "--device-diversity",
            "--backend",
            "cuda",
            "--search-strategy",
            "lga",
            "--rmsd-metric",
            "symmetry",
        ],
    ] {
        let output = screen(&manifest, &dir.join("unwritten"), &args);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("--device-diversity requires"));
        assert!(!dir.join("unwritten/batch_manifest.json").exists());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires one visible NVIDIA device"]
fn live_population_diversity_matches_host_for_both_strategies() {
    let dir = scratch("population-parity");
    let manifest = write_manifest(
        &dir,
        &[
            task("seed-42", "3ptb", r#", "seed":42"#),
            task("seed-43", "3ptb", r#", "seed":43"#),
        ],
    );
    for strategy in ["csa", "lga"] {
        let common = [
            "--backend",
            "cuda",
            "--search-strategy",
            strategy,
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "16",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--spacing",
            "1.0",
        ];
        let reference = dir.join(format!("{strategy}-host"));
        let device = dir.join(format!("{strategy}-device"));
        for (out, flags) in [
            (&reference, common.to_vec()),
            (&device, [&common[..], &["--device-diversity"]].concat()),
        ] {
            let output = screen(&manifest, out, &flags);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let actual = summary_rows(&device);
        let expected = summary_rows(&reference);
        assert_eq!(actual.len(), 2);
        for (a, b) in actual.iter().zip(&expected) {
            for field in [
                "task_id",
                "status",
                "best_reported_score",
                "total_evaluations",
                "modes_written",
            ] {
                assert_eq!(a[field], b[field], "{strategy} {field}");
            }
            let id = &a["task_id"];
            for name in ["scores.tsv", "poses.pdbqt", "poses.sdf"] {
                let path = Path::new("tasks").join(id).join(name);
                assert_eq!(
                    fs::read(device.join(&path)).unwrap(),
                    fs::read(reference.join(&path)).unwrap()
                );
            }
            let run =
                fs::read_to_string(device.join("tasks").join(id).join("manifest.json")).unwrap();
            assert!(run.contains(r#""population_diversity": "cuda-direct-f64""#));
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
struct PinnedScreen(fs::File);

#[cfg(target_os = "linux")]
impl PinnedScreen {
    fn new() -> Self {
        Self(fs::File::open(env!("CARGO_BIN_EXE_ferrumdock")).unwrap())
    }

    fn command(&self, args: &[&str]) -> Output {
        use std::os::fd::AsRawFd;
        // Resume requires the same executable bytes. Cargo can replace the
        // binary path while another worktree builds into a shared target.
        let binary = format!("/proc/{}/fd/{}", std::process::id(), self.0.as_raw_fd());
        Command::new(binary).args(args).output().unwrap()
    }

    fn run(&self, manifest: &str, output: &Path, options: &[&str]) -> Output {
        let args = [
            "screen",
            "--manifest",
            manifest,
            "--out-dir",
            output.to_str().unwrap(),
        ];
        self.command(&[&args[..], options].concat())
    }
}

#[cfg(target_os = "linux")]
#[test]
fn resumable_screen_verifies_request_and_keeps_terminal_failures_immutable() {
    let ferrumdock = PinnedScreen::new();
    let dir = scratch("resume-request");
    let out = dir.join("out");
    let tasks = [
        task("done", "3ptb", r#", "seed": 17"#),
        task("bad", "unknown-resume-fixture", ""),
    ];
    let manifest = write_manifest(&dir, &tasks);
    let args = [&FAST[..], &["--resume", "--cpu-threads", "1"]].concat();
    let first = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(first.status.code(), Some(1), "{first:?}");
    assert!(out.join("batch_manifest.json").exists(), "{first:?}");
    let initial = fs::read(out.join("journal.jsonl")).unwrap();
    let summary = fs::read(out.join("batch_summary.tsv")).unwrap();
    let artifact = fs::read(out.join("tasks/done/poses.pdbqt")).unwrap();
    assert_eq!(summary_rows(&out)[1]["failure_kind"], "preparation");

    // Formatting the input JSON differently leaves the effective request intact.
    fs::write(&manifest, format!("[ {} ]\n", tasks.join(", "))).unwrap();
    let second = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(second.status.code(), Some(1), "{second:?}");
    assert!(
        String::from_utf8_lossy(&second.stdout).contains("Verified finalized"),
        "{second:?}"
    );
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), initial);
    assert_eq!(fs::read(out.join("batch_summary.tsv")).unwrap(), summary);

    let changed = ferrumdock.run(&manifest, &out, &[&args[..], &["--seed", "33"]].concat());
    assert_eq!(changed.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&changed.stderr).contains("request or shard digest mismatch"));
    let overwrite = ferrumdock.run(&manifest, &out, &["--overwrite"]);
    assert_eq!(overwrite.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&overwrite.stderr).contains("cannot be overwritten"));
    assert_eq!(
        fs::read(out.join("tasks/done/poses.pdbqt")).unwrap(),
        artifact
    );
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), initial);
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn verified_slurm_shards_reconcile_in_original_order_with_single_screen_results() {
    let ferrumdock = PinnedScreen::new();
    let dir = scratch("journal-shards");
    let single = dir.join("single");
    let left = dir.join("left");
    let right = dir.join("right");
    let out = dir.join("reconciled");
    let manifest = write_manifest(
        &dir,
        &[
            task("zeta", "3ptb", r#", "seed": 17"#),
            task("alpha", "3ptb", r#", "seed": 19"#),
            task("mu", "3ptb", r#", "seed": 23"#),
        ],
    );
    let shared = [&FAST[..], &["--cpu-threads", "1"]].concat();
    let single_run = ferrumdock.run(&manifest, &single, &[&shared[..], &["--resume"]].concat());
    assert!(single_run.status.success(), "{single_run:?}");
    for (path, index) in [(&left, "0"), (&right, "1")] {
        let run = ferrumdock.run(
            &manifest,
            path,
            &[&shared[..], &["--shard-index", index, "--shard-count", "2"]].concat(),
        );
        assert!(run.status.success(), "{run:?}");
    }
    let sources = format!("{},{}", right.display(), left.display());
    let merge = |sources: &str, path: &Path| {
        ferrumdock.command(&[
            "screen",
            "--merge-shards",
            sources,
            "--out-dir",
            path.to_str().unwrap(),
        ])
    };
    let reconciled = merge(&sources, &out);
    assert!(reconciled.status.success(), "{reconciled:?}");
    let ledger = fs::read_to_string(out.join("task_ledger.jsonl")).unwrap();
    let rows: Vec<_> = ledger.lines().skip(1).collect();
    assert_eq!(rows.len(), 3);
    let single_rows = summary_rows(&single);
    for (index, (row, expected)) in rows.iter().zip(single_rows).enumerate() {
        let id = &expected["task_id"];
        assert!(
            row.contains(&format!(
                r#""ordinal":{index},"task_id":"{id}","attempt":1"#
            )),
            "{row}"
        );
        assert!(row.contains(r#""status":"completed""#), "{row}");
        assert!(
            row.contains(&format!(
                r#""total_evaluations":{}"#,
                expected["total_evaluations"]
            )),
            "{row}"
        );
        let shard = if index % 2 == 0 { &left } else { &right };
        for leaf in ["poses.pdbqt", "scores.tsv"] {
            let relative = Path::new("tasks").join(id).join(leaf);
            let bytes = fs::read(single.join(&relative)).unwrap();
            assert_eq!(bytes, fs::read(shard.join(relative)).unwrap());
            let digest = fd_chem::sha256_hex(&bytes);
            assert!(row.contains(&digest), "{row}");
        }
    }
    for invalid in [
        left.display().to_string(),
        format!("{0},{0}", left.display()),
    ] {
        let target = dir.join("incomplete");
        assert_eq!(merge(&invalid, &target).status.code(), Some(1));
        assert!(!target.exists());
    }
    let nested = left.join("nested").join("duplicate-results");
    let nested_merge = merge(&sources, &nested);
    assert_eq!(nested_merge.status.code(), Some(1), "{nested_merge:?}");
    assert!(!left.join("nested").exists());
    fs::write(right.join("tasks/alpha/poses.pdbqt"), b"corrupt").unwrap();
    let target = dir.join("corrupt");
    let corrupt = merge(&sources, &target);
    assert_eq!(corrupt.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&corrupt.stderr).contains("SHA-256 mismatch"));
    assert!(!target.exists());
    fs::remove_dir_all(dir).unwrap();
}

// ---- `screen --result-schema v1`: canonical fd-result-v1 for fresh CPU screens.

const CANONICAL_FAST: [&str; 12] = [
    "--exhaustiveness",
    "2",
    "--mc-steps",
    "2",
    "--local-evals",
    "48",
    "--num-modes",
    "2",
    "--spacing",
    "1.0",
    "--cpu-threads",
    "1",
];

fn canonical_batches(dataset: &Path, table: &str) -> Vec<arrow_array::RecordBatch> {
    let file = fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn canonical_strings(dataset: &Path, table: &str, column: &str) -> Vec<Option<String>> {
    canonical_batches(dataset, table)
        .iter()
        .flat_map(|batch| {
            let values = batch
                .column_by_name(column)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            (0..values.len())
                .map(|i| (!values.is_null(i)).then(|| values.value(i).to_owned()))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn canonical_ids(dataset: &Path, table: &str, column: &str) -> Vec<String> {
    canonical_strings(dataset, table, column)
        .into_iter()
        .map(Option::unwrap)
        .collect()
}

fn canonical_counts(dataset: &Path, table: &str, column: &str) -> Vec<Option<u64>> {
    canonical_batches(dataset, table)
        .iter()
        .flat_map(|batch| {
            let values = batch
                .column_by_name(column)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            (0..values.len())
                .map(|i| (!values.is_null(i)).then(|| values.value(i)))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn canonical_coordinates(dataset: &Path) -> Vec<Vec<f64>> {
    canonical_batches(dataset, "poses")
        .iter()
        .flat_map(|batch| {
            let list = batch
                .column_by_name("coordinates_xyz")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            (0..list.len())
                .map(|i| {
                    let values = list.value(i);
                    let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
                    values.values().to_vec()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn validated_poses(dataset: &Path) -> usize {
    let out = bin(&["validate-results", dataset.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .strip_prefix("validated_poses = ")
        .unwrap()
        .parse()
        .unwrap()
}

fn canonical_screen(manifest: &str, dir: &Path, name: &str, extra: &[&str]) -> (Output, PathBuf) {
    let dataset = dir.join(name);
    let out_dir = dir.join(format!("{name}-out"));
    let mut args: Vec<&str> = vec![
        "--parquet-dir",
        dataset.to_str().unwrap(),
        "--result-schema",
        "v1",
        "--seed",
        "3",
    ];
    // Options the caller overrides replace the helper's default.
    let mut fast = CANONICAL_FAST.to_vec();
    if extra.contains(&"--num-modes") {
        let at = fast.iter().position(|a| *a == "--num-modes").unwrap();
        fast.drain(at..at + 2);
    }
    args.extend_from_slice(&fast);
    // The strict hard-reference finalizer is the only qualified v1 path.
    if !extra.contains(&"--refine-direct") {
        args.extend(["--refine-direct", "rescore"]);
    }
    args.extend_from_slice(extra);
    (screen(manifest, &out_dir, &args), dataset)
}

fn mixed_canonical_manifest(dir: &Path) -> String {
    let tiny = format!(
        r#"{{"task_id": "tiny", "receptor": "{}", "ligand": "{}", "box": {{"center": [-1.8555, 14.366, 16.748], "size": [0.5, 0.5, 0.5]}}}}"#,
        complex_file("3ptb", "receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
    );
    let missing = format!(
        r#"{{"task_id": "missing", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
        complex_file("3ptb", "no-such-receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
        complex_file("3ptb", "box.json"),
    );
    write_manifest(
        dir,
        &[
            task("good-1", "3ptb", ""),
            tiny,
            missing,
            // Same prepared inputs and box, another seed.
            task("good-2", "3ptb", r#", "seed": 9"#),
        ],
    )
}

#[test]
fn canonical_screen_publishes_one_terminal_row_per_task_in_manifest_order() {
    let dir = scratch("canonical-mixed");
    let manifest = mixed_canonical_manifest(&dir);
    let (first, a) = canonical_screen(&manifest, &dir, "a", &[]);
    assert_eq!(first.status.code(), Some(1));
    let (second, b) = canonical_screen(&manifest, &dir, "b", &[]);
    assert_eq!(second.status.code(), Some(1));
    // Exit 1 reports the failed tasks; the dataset itself is complete.
    assert!(String::from_utf8_lossy(&first.stderr).contains("2 of 4 tasks did not complete"));
    assert_eq!(validated_poses(&a), 4);
    assert!(fs::read_to_string(a.join("manifest.json"))
        .unwrap()
        .contains("\"schema\":\"fd-result-v1\""));

    let ids = canonical_ids(&a, "tasks", "task_id");
    assert_eq!(ids, ["good-1", "tiny", "missing", "good-2"]);
    assert_eq!(
        canonical_ids(&a, "tasks", "status"),
        ["completed", "no_valid_pose", "rejected", "completed"]
    );
    assert_eq!(
        canonical_counts(&a, "tasks", "logical_ordinal"),
        [Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(
        canonical_counts(&a, "tasks", "retained_count"),
        [Some(2), Some(0), Some(0), Some(2)]
    );
    // Known effort stays known; a preparation rejection never ran anything.
    let work = canonical_counts(&a, "tasks", "work_evaluations");
    assert!(work[0].unwrap() > 0 && work[1].unwrap() > 0);
    assert_eq!(work[2], Some(0));
    // No observed execution is invented for the unresolved input.
    let execution = canonical_strings(&a, "tasks", "execution_identity_id");
    assert!(execution[0].is_some() && execution[1].is_some() && execution[3].is_some());
    assert!(execution[2].is_none());
    let codes = canonical_strings(&a, "tasks", "error_code");
    assert_eq!(codes[2].as_deref(), Some("preparation_failed"));
    assert!(codes[0].is_none() && codes[3].is_none());
    let operations = canonical_ids(&a, "tasks", "operation");
    assert!(operations.iter().all(|o| o == "screen"));

    // Duplicate inputs publish one molecule and one conformer per prepared
    // receptor and ligand, shared by both completed tasks.
    assert_eq!(canonical_ids(&a, "molecules", "molecule_id").len(), 2);
    assert_eq!(canonical_ids(&a, "conformers", "conformer_id").len(), 2);
    assert_eq!(
        canonical_ids(&a, "molecules", "role"),
        ["receptor", "ligand"]
    );
    // Ranks are per task and the seed enters the request identity.
    assert_eq!(
        canonical_counts(&a, "poses", "rank"),
        [Some(1), Some(2), Some(1), Some(2)]
    );
    let task_of_pose = canonical_ids(&a, "poses", "task_id");
    assert_eq!(task_of_pose, ["good-1", "good-1", "good-2", "good-2"]);
    let digests = canonical_ids(&a, "tasks", "request_digest");
    assert_eq!(
        digests
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4
    );

    // Exact post-finalization coordinates: the rank-1 pose equals the legacy
    // pose file of the same task to its printed precision.
    let coordinates = canonical_coordinates(&a);
    let legacy = fs::read_to_string(dir.join("a-out/tasks/good-1/poses.pdbqt")).unwrap();
    let model: Vec<_> = legacy
        .split("ENDMDL")
        .next()
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
        .map(|l| {
            let at =
                |from: usize| format!("{:.3}", l[from..from + 8].trim().parse::<f64>().unwrap());
            [at(30), at(38), at(46)]
        })
        .collect();
    let mut canonical: Vec<_> = coordinates[0]
        .chunks(3)
        .map(|c| {
            [
                format!("{:.3}", c[0]),
                format!("{:.3}", c[1]),
                format!("{:.3}", c[2]),
            ]
        })
        .collect();
    let mut model = model;
    canonical.sort();
    model.sort();
    assert_eq!(canonical, model);

    // The same manifest and options publish the same logical content.
    for (table, column) in [
        ("tasks", "task_id"),
        ("tasks", "request_digest"),
        ("tasks", "execution_identity_id"),
        ("molecules", "molecule_id"),
        ("conformers", "conformer_id"),
    ] {
        assert_eq!(
            canonical_strings(&a, table, column),
            canonical_strings(&b, table, column),
            "{table}.{column}"
        );
    }
    assert_eq!(canonical_coordinates(&a), canonical_coordinates(&b));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn canonical_screen_unresolved_request_digest_is_a_separate_deterministic_domain() {
    let dir = scratch("canonical-unresolved");
    let missing = |id: &str, receptor: &str| {
        format!(
            r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
            complex_file("3ptb", receptor),
            complex_file("3ptb", "ligand.fdmol"),
            complex_file("3ptb", "box.json"),
        )
    };
    let manifest = write_manifest(
        &dir,
        &[
            missing("gone-a", "absent-a.fdmol"),
            missing("gone-b", "absent-b.fdmol"),
            task("ok", "3ptb", ""),
        ],
    );
    let (run, a) = canonical_screen(&manifest, &dir, "a", &[]);
    assert_eq!(run.status.code(), Some(1));
    let (_, b) = canonical_screen(&manifest, &dir, "b", &[]);
    let first = canonical_ids(&a, "tasks", "request_digest");
    assert_eq!(first, canonical_ids(&b, "tasks", "request_digest"));
    // Distinct labels never collide, and neither equals a resolved request.
    assert_eq!(
        first
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3
    );
    assert!(first.iter().all(|d| d.starts_with("sha256:")));
    // The failed ligand-less tasks cite no molecule and no path.
    let dataset_text: Vec<u8> = fs::read(a.join("chunks/000000/tasks.parquet")).unwrap();
    assert!(!String::from_utf8_lossy(&dataset_text).contains("absent-a"));
    assert_eq!(validated_poses(&a), 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn canonical_screen_all_failed_batch_still_publishes_terminal_rows() {
    let dir = scratch("canonical-all-failed");
    let manifest = write_manifest(
        &dir,
        &[format!(
            r#"{{"task_id": "only", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
            complex_file("3ptb", "absent.fdmol"),
            complex_file("3ptb", "ligand.fdmol"),
            complex_file("3ptb", "box.json"),
        )],
    );
    let (run, dataset) = canonical_screen(&manifest, &dir, "ds", &[]);
    assert_eq!(run.status.code(), Some(1));
    assert_eq!(validated_poses(&dataset), 0);
    assert_eq!(canonical_ids(&dataset, "tasks", "status"), ["rejected"]);
    assert!(canonical_ids(&dataset, "molecules", "molecule_id").is_empty());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_preview_stays_the_default_and_explicit_preview_matches() {
    let dir = scratch("canonical-preview");
    let manifest = write_manifest(&dir, &[task("p", "3ptb", "")]);
    for (name, schema) in [("default", None), ("explicit", Some("preview"))] {
        let dataset = dir.join(name);
        let out_dir = dir.join(format!("{name}-out"));
        let mut extra = vec!["--parquet-dir", dataset.to_str().unwrap(), "--seed", "3"];
        if let Some(schema) = schema {
            extra.extend(["--result-schema", schema]);
        }
        extra.extend(CANONICAL_FAST);
        let run = screen(&manifest, &out_dir, &extra);
        assert_eq!(
            run.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let text = fs::read_to_string(dataset.join("manifest.json")).unwrap();
        assert!(text.contains("fd-screen-parquet-preview-1"), "{text}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn canonical_screen_rejects_unsupported_requests_before_any_work() {
    let dir = scratch("canonical-reject");
    let manifest = write_manifest(&dir, &[task("r", "3ptb", "")]);
    let cases: [(&str, &[&str]); 11] = [
        ("needs-parquet", &["--result-schema", "v1"]),
        (
            "unknown-schema",
            &["--parquet-dir", "P", "--result-schema", "v2"],
        ),
        // Without the strict finalizer neither default nor none is qualified.
        (
            "default-none",
            &["--parquet-dir", "P", "--result-schema", "v1"],
        ),
        (
            "explicit-none",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "none",
            ],
        ),
        (
            "minimize",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "minimize",
            ],
        ),
        (
            "mixed",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s0",
            ],
        ),
        (
            "top-k",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "rescore",
                "--refine-top-k",
                "1",
            ],
        ),
        (
            "gpu",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "rescore",
                "--backend",
                "cuda",
            ],
        ),
        ("preview-resume", &["--parquet-dir", "P", "--resume"]),
        (
            "shards",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "rescore",
                "--shard-index",
                "0",
                "--shard-count",
                "2",
            ],
        ),
        (
            "non-mc",
            &[
                "--parquet-dir",
                "P",
                "--result-schema",
                "v1",
                "--refine-direct",
                "rescore",
                "--search-strategy",
                "lga",
            ],
        ),
    ];
    for (label, flags) in cases {
        let dataset = dir.join(format!("{label}-ds"));
        let out_dir = dir.join(format!("{label}-out"));
        let flags: Vec<String> = flags
            .iter()
            .map(|f| {
                if *f == "P" {
                    dataset.to_str().unwrap().to_owned()
                } else {
                    (*f).to_owned()
                }
            })
            .collect();
        let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
        let run = screen(&manifest, &out_dir, &flags);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{label}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(!dataset.exists() && !out_dir.exists(), "{label} did work");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn canonical_screen_enforces_the_task_and_pose_caps_before_work() {
    let dir = scratch("canonical-caps");
    let many: Vec<String> = (0..1025)
        .map(|i| task(&format!("t{i}"), "3ptb", ""))
        .collect();
    let manifest = write_manifest(&dir, &many);
    let (run, dataset) = canonical_screen(&manifest, &dir, "tasks", &[]);
    assert_eq!(
        run.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(!dataset.exists() && !dir.join("tasks-out").exists());

    let one = write_manifest(&dir, &[task("one", "3ptb", "")]);
    let (run, dataset) = canonical_screen(&one, &dir, "poses", &["--num-modes", "20000"]);
    assert_eq!(
        run.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stderr).contains("capacity exceeded"));
    assert!(!dataset.exists() && !dir.join("poses-out").exists());
    fs::remove_dir_all(dir).unwrap();
}

fn write_checksum_free_screen_ligand(dir: &Path, dx: f64, target_total_bytes: usize) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let raw_manifest = fs::read_to_string(complex_file("3ptb", "ligand.fdmol")).unwrap();
    let mut manifest = String::with_capacity(raw_manifest.len());
    for line in raw_manifest.lines() {
        if !line.starts_with("input_sha256 ") {
            manifest.push_str(line);
            manifest.push('\n');
        }
    }
    assert!(!manifest.contains("input_sha256"));
    let fdmol = dir.join("ligand.fdmol");
    fs::write(&fdmol, &manifest).unwrap();

    let raw_pdbqt = fs::read_to_string(complex_file("3ptb", "ligand.pdbqt")).unwrap();
    let mut pdbqt = String::with_capacity(
        target_total_bytes
            .saturating_sub(manifest.len())
            .max(raw_pdbqt.len())
            + 64,
    );
    for line in raw_pdbqt.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let x: f64 = line[30..38].trim().parse().unwrap();
            pdbqt.push_str(&line[..30]);
            pdbqt.push_str(&format!("{:8.3}", x + dx));
            pdbqt.push_str(&line[38..]);
        } else {
            pdbqt.push_str(line);
        }
        pdbqt.push('\n');
    }
    let base_total = manifest.len() + pdbqt.len();
    if base_total < target_total_bytes {
        let mut remaining = target_total_bytes - base_total;
        let blank_line = format!("{}\n", " ".repeat(2047));
        while remaining >= blank_line.len() {
            pdbqt.push_str(&blank_line);
            remaining -= blank_line.len();
        }
        if remaining > 0 {
            pdbqt.push_str(&" ".repeat(remaining - 1));
            pdbqt.push('\n');
        }
    }
    fs::write(dir.join("ligand.pdbqt"), &pdbqt).unwrap();
    fdmol
}

#[test]
fn canonical_screen_retains_distinct_checksum_free_conformers_and_enforces_input_byte_cap() {
    let dir = scratch("canonical-checksum-free");
    let lig_a = write_checksum_free_screen_ligand(&dir.join("lig-a"), 0.0, 0);
    let lig_b = write_checksum_free_screen_ligand(&dir.join("lig-b"), 0.75, 0);
    assert_eq!(fs::read(&lig_a).unwrap(), fs::read(&lig_b).unwrap());

    let entry = |id: &str, lig: &Path| {
        format!(
            r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
            complex_file("3ptb", "receptor.fdmol"),
            lig.display(),
            complex_file("3ptb", "box.json"),
        )
    };
    let manifest = write_manifest(&dir, &[entry("cf-a", &lig_a), entry("cf-b", &lig_b)]);
    let (run, dataset) = canonical_screen(&manifest, &dir, "pair", &[]);
    assert_eq!(
        run.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(validated_poses(&dataset), 4);
    assert_eq!(
        canonical_ids(&dataset, "molecules", "role"),
        ["receptor", "ligand"]
    );
    let conformer_ids = canonical_ids(&dataset, "conformers", "conformer_id");
    assert_eq!(conformer_ids.len(), 3);
    let conformer_coords: Vec<Vec<f64>> = canonical_batches(&dataset, "conformers")
        .iter()
        .flat_map(|batch| {
            let list = batch
                .column_by_name("coordinates_xyz")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            (0..list.len())
                .map(|i| {
                    let values = list.value(i);
                    values
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_ne!(conformer_coords[1], conformer_coords[2]);
    for (a_xyz, b_xyz) in conformer_coords[1]
        .chunks_exact(3)
        .zip(conformer_coords[2].chunks_exact(3))
    {
        assert!((b_xyz[0] - a_xyz[0] - 0.75).abs() < 1e-6);
        assert!((b_xyz[1] - a_xyz[1]).abs() < 1e-6);
        assert!((b_xyz[2] - a_xyz[2]).abs() < 1e-6);
    }
    let pose_conformers = canonical_ids(&dataset, "poses", "ligand_conformer_id");
    assert_eq!(
        pose_conformers,
        [
            conformer_ids[1].clone(),
            conformer_ids[1].clone(),
            conformer_ids[2].clone(),
            conformer_ids[2].clone(),
        ]
    );
    let request_digests = canonical_ids(&dataset, "tasks", "request_digest");
    assert_eq!(request_digests.len(), 2);
    assert_ne!(
        request_digests[0], request_digests[1],
        "distinct checksum-free starting conformers must produce distinct request digests"
    );

    // Explicit over-limit (> 16 MiB) input byte count across a checksum-free
    // same-manifest pair: each task alone is 9 MiB (< 16 MiB), combined > 16 MiB.
    let big_a = write_checksum_free_screen_ligand(&dir.join("big-a"), 0.0, 9 * 1024 * 1024);
    let big_b = write_checksum_free_screen_ligand(&dir.join("big-b"), 0.75, 9 * 1024 * 1024);
    assert_eq!(fs::read(&big_a).unwrap(), fs::read(&big_b).unwrap());
    let over_manifest = write_manifest(&dir, &[entry("big-1", &big_a), entry("big-2", &big_b)]);
    let (over_run, over_ds) = canonical_screen(&over_manifest, &dir, "over-bytes", &[]);
    assert_eq!(
        over_run.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&over_run.stderr)
    );
    assert!(String::from_utf8_lossy(&over_run.stderr).contains("capacity exceeded"));
    assert!(!over_ds.exists() && !dir.join("over-bytes-out").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn canonical_screen_failed_task_request_binds_box_values_never_paths() {
    let dir = scratch("canonical-box");
    let explicit = |id: &str, size: f64| {
        format!(
            r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box": {{"center": [0, 0, 0], "size": [{size}, 10, 10]}}}}"#,
            complex_file("3ptb", "absent-receptor.fdmol"),
            complex_file("3ptb", "ligand.fdmol"),
        )
    };
    let boxed = |id: &str, folder: &str, size: f64| {
        let path = dir.join(folder);
        fs::create_dir_all(&path).unwrap();
        fs::write(
            path.join("box.json"),
            format!(r#"{{"center": [0, 0, 0], "size": [{size}, 10, 10]}}"#),
        )
        .unwrap();
        format!(
            r#"{{"task_id": "{id}", "receptor": "{}", "ligand": "{}", "box_json": "{}"}}"#,
            complex_file("3ptb", "absent-receptor.fdmol"),
            complex_file("3ptb", "ligand.fdmol"),
            path.join("box.json").display()
        )
    };
    // Same task label so only the box can tell the requests apart.
    let digests = |name: &str, entry: String| {
        let manifest = write_manifest(&dir, &[entry]);
        let (run, dataset) = canonical_screen(&manifest, &dir, name, &[]);
        assert_eq!(run.status.code(), Some(1));
        let digest = canonical_ids(&dataset, "tasks", "request_digest")[0].clone();
        let raw = fs::read(dataset.join("chunks/000000/tasks.parquet")).unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        assert!(!text.contains("absent-receptor") && !text.contains(dir.to_str().unwrap()));
        let messages = canonical_strings(&dataset, "tasks", "error_message");
        assert_eq!(
            messages[0].as_deref(),
            Some("an input could not be prepared")
        );
        digest
    };
    let a = digests("e20", explicit("same", 20.0));
    assert_eq!(a, digests("e20-again", explicit("same", 20.0)));
    assert_ne!(a, digests("e24", explicit("same", 24.0)));
    // A box file binds its values: relocating it keeps the digest, editing
    // it changes the digest.
    let j = digests("j20", boxed("same", "one", 20.0));
    assert_eq!(j, digests("j20-moved", boxed("same", "two", 20.0)));
    assert_ne!(j, digests("j24", boxed("same", "three", 24.0)));
    fs::remove_dir_all(dir).unwrap();
}

// ---- `screen --resume --result-schema v1`: canonical results through the journal.

/// Cells of every canonical row without the columns derived from the run id.
fn canonical_projection(dataset: &Path) -> Vec<String> {
    let mut rows = Vec::new();
    for table in ["molecules", "conformers", "tasks", "poses"] {
        for batch in canonical_batches(dataset, table) {
            for row in 0..batch.num_rows() {
                let cells: Vec<_> = batch
                    .schema()
                    .fields()
                    .iter()
                    .zip(batch.columns())
                    .filter(|(field, _)| {
                        !matches!(
                            field.name().as_str(),
                            "run_id" | "pose_id" | "parent_pose_id" | "evaluations"
                        )
                    })
                    .map(|(field, column)| format!("{}={:?}", field.name(), column.slice(row, 1)))
                    .collect();
                rows.push(format!("{table}:{}", cells.join("|")));
            }
        }
    }
    rows
}

#[cfg(target_os = "linux")]
fn resume_args<'a>(dataset: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "--parquet-dir",
        dataset,
        "--result-schema",
        "v1",
        "--refine-direct",
        "rescore",
        "--resume",
    ];
    if !extra.contains(&"--seed") {
        args.extend(["--seed", "3"]);
    }
    // Options the caller overrides replace the default.
    let mut fast = CANONICAL_FAST.to_vec();
    if extra.contains(&"--num-modes") {
        let at = fast.iter().position(|a| *a == "--num-modes").unwrap();
        fast.drain(at..at + 2);
    }
    args.extend_from_slice(&fast);
    args.extend_from_slice(extra);
    args
}

#[cfg(target_os = "linux")]
fn tree(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                out.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned(),
                );
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_screen_matches_the_fresh_dataset_and_seals_each_task_once() {
    let ferrumdock = PinnedScreen::new();
    let dir = scratch("canonical-resume");
    let manifest = mixed_canonical_manifest(&dir);
    let (fresh, fresh_dataset) = canonical_screen(&manifest, &dir, "fresh", &[]);
    assert_eq!(fresh.status.code(), Some(1));

    let dataset = dir.join("resumed");
    let out = dir.join("resumed-out");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("2 of 4 tasks did not complete"));
    assert_eq!(validated_poses(&dataset), 4);
    // Terminal rows, work and final coordinates equal the fresh route's.
    assert_eq!(
        canonical_projection(&dataset),
        canonical_projection(&fresh_dataset)
    );
    assert_eq!(
        canonical_ids(&dataset, "tasks", "task_id"),
        ["good-1", "tiny", "missing", "good-2"]
    );
    assert_eq!(
        canonical_ids(&dataset, "tasks", "status"),
        ["completed", "no_valid_pose", "rejected", "completed"]
    );
    let work = canonical_counts(&dataset, "tasks", "work_evaluations");
    assert!(work[0].is_some_and(|spent| spent > 0), "{work:?}");

    // The journal binds the canonical schema and seals exactly one single-task
    // dataset next to the legacy files of every terminal, failures included.
    let journal = fs::read_to_string(out.join("journal.jsonl")).unwrap();
    assert!(journal
        .lines()
        .next()
        .unwrap()
        .contains(r#""result_schema":"fd-result-v1""#));
    assert_eq!(journal.matches(r#""kind":"committed""#).count(), 4);
    assert!(journal.contains(r#""dataset_sha256":"#));
    let sealed = [
        "canonical/chunks/000000/conformers.parquet",
        "canonical/chunks/000000/molecules.parquet",
        "canonical/chunks/000000/poses.parquet",
        "canonical/chunks/000000/tasks.parquet",
        "canonical/manifest.json",
    ];
    assert_eq!(tree(&out.join("tasks/missing")), sealed);
    let mut completed = vec!["manifest.json", "poses.pdbqt", "poses.sdf", "scores.tsv"];
    completed.extend(sealed);
    completed.sort();
    assert_eq!(tree(&out.join("tasks/good-1")), completed);
    let first_pose_ids = canonical_ids(&dataset, "poses", "pose_id");

    // A finished journal verifies and neither rewrites nor republishes anything.
    let before = (
        fs::read(out.join("journal.jsonl")).unwrap(),
        fs::read(dataset.join("manifest.json")).unwrap(),
    );
    let again = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(again.status.code(), Some(1), "{again:?}");
    assert!(String::from_utf8_lossy(&again.stdout).contains("Verified finalized"));
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), before.0);
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), before.1);
    assert_eq!(canonical_ids(&dataset, "poses", "pose_id"), first_pose_ids);
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_adopts_only_the_exactly_committed_dataset() {
    let ferrumdock = PinnedScreen::new();
    let dir = scratch("canonical-adopt");
    let manifest = mixed_canonical_manifest(&dir);
    let dataset = dir.join("ds");
    let out = dir.join("out");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    let committed = fs::read(dataset.join("manifest.json")).unwrap();
    let batch = |name: &str| out.join(name);
    // Return the published batch files to the journal's staging directory,
    // the state of a finalized journal whose publication was interrupted.
    let drop_batch = || {
        let private = out.join(".screen-journal");
        let stage = fs::read_dir(&private)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("batch-")
            })
            .unwrap();
        for name in ["batch_summary.tsv", "batch_manifest.json"] {
            if out.join(name).exists() {
                fs::rename(out.join(name), stage.join(name)).unwrap();
            }
        }
    };
    let summary = fs::read(batch("batch_summary.tsv")).unwrap();

    // Interrupted after the dataset, before the batch completion marker.
    drop_batch();
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert_eq!(fs::read(batch("batch_summary.tsv")).unwrap(), summary);
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), committed);

    // Dataset and marker both missing: rebuilt only from the sealed tasks and
    // accepted only because its digest equals the durable commitment.
    drop_batch();
    fs::rename(&dataset, dir.join("moved-away")).unwrap();
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), committed);
    assert_eq!(validated_poses(&dataset), 4);
    assert!(batch("batch_manifest.json").exists());

    // A different dataset at the destination is never adopted or replaced.
    drop_batch();
    fs::create_dir(dir.join("foreign-in")).unwrap();
    let foreign_manifest = write_manifest(&dir.join("foreign-in"), &[task("only", "3ptb", "")]);
    let (foreign, foreign_dataset) = canonical_screen(&foreign_manifest, &dir, "foreign", &[]);
    assert_eq!(foreign.status.code(), Some(0), "{foreign:?}");
    let foreign_bytes = fs::read(foreign_dataset.join("manifest.json")).unwrap();
    fs::rename(&dataset, dir.join("original")).unwrap();
    fs::rename(&foreign_dataset, &dataset).unwrap();
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("durable commitment"),
        "{run:?}"
    );
    assert_eq!(
        fs::read(dataset.join("manifest.json")).unwrap(),
        foreign_bytes
    );
    assert!(!batch("batch_manifest.json").exists());
    fs::remove_dir_all(&dataset).unwrap();
    fs::rename(dir.join("original"), &dataset).unwrap();

    // A sealed artifact changed after the commit is refused, not reparsed.
    let pose_file = out.join("tasks/good-1/canonical/chunks/000000/poses.parquet");
    let genuine = fs::read(&pose_file).unwrap();
    let mut tampered = genuine.clone();
    tampered[genuine.len() / 2] ^= 1;
    fs::write(&pose_file, tampered).unwrap();
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("SHA-256 mismatch"));
    fs::write(&pose_file, genuine).unwrap();

    // So is a directory swapped for a link.
    let sealed_dir = out.join("tasks/good-1/canonical");
    fs::rename(&sealed_dir, dir.join("elsewhere")).unwrap();
    std::os::unix::fs::symlink(dir.join("elsewhere"), &sealed_dir).unwrap();
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("real directory"));
    assert!(!batch("batch_manifest.json").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_never_adopts_an_uncommitted_dataset_and_rejects_incompatible_requests() {
    let ferrumdock = PinnedScreen::new();
    let dir = scratch("canonical-compat");
    let manifest = write_manifest(&dir, &[task("one", "3ptb", "")]);

    // No journal and an existing destination: refused before any output.
    let occupied = dir.join("occupied");
    fs::create_dir(&occupied).unwrap();
    let out = dir.join("out");
    let args = resume_args(occupied.to_str().unwrap(), &[]);
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(2), "{run:?}");
    assert!(!out.exists());
    assert_eq!(fs::read_dir(&occupied).unwrap().count(), 0);
    fs::remove_dir(&occupied).unwrap();

    let dataset = dir.join("ds");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    let run = ferrumdock.run(&manifest, &out, &args);
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    let journal = fs::read(out.join("journal.jsonl")).unwrap();
    // Changed policy or a legacy request cannot resume a canonical journal.
    for extra in [vec!["--num-modes", "1"], vec!["--seed", "4"]] {
        let changed = resume_args(dataset.to_str().unwrap(), &extra);
        let run = ferrumdock.run(&manifest, &out, &changed);
        assert_eq!(run.status.code(), Some(1), "{run:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains("digest mismatch"));
    }
    let mut legacy = vec!["--resume", "--seed", "3"];
    legacy.extend(CANONICAL_FAST);
    let run = ferrumdock.run(&manifest, &out, &legacy);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("digest mismatch"));
    let preview = ferrumdock.run(
        &manifest,
        &out,
        &["--resume", "--parquet-dir", dataset.to_str().unwrap()],
    );
    assert_eq!(preview.status.code(), Some(2), "{preview:?}");
    // And a legacy flat journal rejects a canonical request.
    let legacy_out = dir.join("legacy-out");
    let mut flat = vec!["--resume", "--seed", "3"];
    flat.extend(CANONICAL_FAST);
    let run = ferrumdock.run(&manifest, &legacy_out, &flat);
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    let header = fs::read_to_string(legacy_out.join("journal.jsonl")).unwrap();
    assert!(!header.lines().next().unwrap().contains("result_schema"));
    let other = dir.join("other-ds");
    let canonical = resume_args(other.to_str().unwrap(), &[]);
    let run = ferrumdock.run(&manifest, &legacy_out, &canonical);
    assert_eq!(run.status.code(), Some(1), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("digest mismatch"));
    assert!(!other.exists());
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), journal);
    fs::remove_dir_all(dir).unwrap();
}
