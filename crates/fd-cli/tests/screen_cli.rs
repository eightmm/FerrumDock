//! `ferrumdock screen` end-to-end: receptor-grid reuse, per-task isolation,
//! bounded grid-cache eviction, manifest validation and exit semantics.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, Float64Array, ListArray, RecordBatch, UInt64Array};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{Parser, Value};

mod support;
use support::{assert_success, run as bin};

#[path = "support/canonical.rs"]
mod canonical;
use canonical::{required_strings as canonical_ids, validated_poses};

fn complex_file(id: &str, name: &str) -> String {
    format!(
        "{}/../../fixtures/pdb_complexes/{id}/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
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

/// One manifest entry with explicit inputs; `tail` is its box member.
fn entry(id: &str, receptor: &str, ligand: &str, tail: &str) -> String {
    format!(r#"{{"task_id": "{id}", "receptor": "{receptor}", "ligand": "{ligand}", {tail}}}"#)
}

fn box_file_entry(id: &str, receptor: &str, ligand: &str, box_json: &str) -> String {
    entry(
        id,
        receptor,
        ligand,
        &format!(r#""box_json": "{box_json}""#),
    )
}

/// The 3ptb ligand and box with a named receptor file from the same folder.
fn entry_3ptb(id: &str, receptor: &str) -> String {
    box_file_entry(
        id,
        &complex_file("3ptb", receptor),
        &complex_file("3ptb", "ligand.fdmol"),
        &complex_file("3ptb", "box.json"),
    )
}

/// A box too small for any pose, so the task ends as `no_valid_pose`.
fn tiny_task() -> String {
    entry(
        "tiny",
        &complex_file("3ptb", "receptor.fdmol"),
        &complex_file("3ptb", "ligand.fdmol"),
        r#""box": {"center": [-1.8555, 14.366, 16.748], "size": [0.5, 0.5, 0.5]}"#,
    )
}

/// 3ptb tasks seeded 1, 2, ... in `ids` order.
fn seeded_tasks(ids: &[&str]) -> Vec<String> {
    ids.iter()
        .zip(1..)
        .map(|(id, seed)| task(id, "3ptb", &format!(r#", "seed": {seed}"#)))
        .collect()
}

fn five_complex_tasks() -> [String; 5] {
    [
        task("3ptb-a", "3ptb", ""),
        task("1stp", "1stp", ""),
        task("1hsg", "1hsg", ""),
        task("10gs", "10gs", ""),
        task("3ptb-b", "3ptb", r#", "seed": 6"#),
    ]
}

/// The 1stp ligand docked against the 3ptb receptor and box.
fn task_1stp_in_3ptb(id: &str, extra: &str) -> String {
    task(id, "1stp", extra)
        .replace(
            &complex_file("1stp", "receptor.fdmol"),
            &complex_file("3ptb", "receptor.fdmol"),
        )
        .replace(
            &complex_file("1stp", "box.json"),
            &complex_file("3ptb", "box.json"),
        )
}

fn write_manifest(dir: &Path, tasks: &[String]) -> String {
    let path = dir.join("manifest.json");
    fs::write(&path, format!("{{\"tasks\": [{}]}}", tasks.join(",\n"))).unwrap();
    path.to_str().unwrap().to_owned()
}

fn single_task_manifest(dir: &Path) -> String {
    write_manifest(dir, &[task("a", "3ptb", "")])
}

fn screen_args<'a>(manifest: &'a str, out_dir: &'a Path, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "screen",
        "--manifest",
        manifest,
        "--out-dir",
        out_dir.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    args
}

fn screen(manifest: &str, out_dir: &Path, extra: &[&str]) -> Output {
    bin(&screen_args(manifest, out_dir, extra))
}

fn screen_fast(manifest: &str, out_dir: &Path, extra: &[&str]) -> Output {
    screen(manifest, out_dir, &[&FAST[..], extra].concat())
}

#[track_caller]
fn screen_ok(manifest: &str, out_dir: &Path, groups: &[&[&str]]) -> Output {
    let args: Vec<&str> = groups.iter().flat_map(|g| g.iter().copied()).collect();
    let output = screen(manifest, out_dir, &args);
    assert_success(&output);
    output
}

#[track_caller]
fn screen_fast_ok(manifest: &str, out_dir: &Path, extra: &[&str]) -> Output {
    screen_ok(manifest, out_dir, &[&FAST, extra])
}

#[track_caller]
fn assert_rust_ptx(text: &str) {
    assert!(text.contains("\"cuda_kernels\": \"rust\""), "{text}");
    assert!(text.contains("\"ptx_source\": \"rust-bundled\""), "{text}");
}

#[track_caller]
fn assert_packed_matches_seq(
    manifest: &str,
    dir: &Path,
    common: &[&str],
    packed_flags: &[&str],
    count: usize,
    files: &[&str],
) -> (PathBuf, PathBuf, Output) {
    let out_seq = dir.join("out-seq");
    let seq_out = screen_ok(manifest, &out_seq, &[common, &["--max-inflight", "1"]]);
    assert_eq!(stdout_count(&seq_out, "tasks_completed"), count);
    assert_eq!(stdout_count(&seq_out, "packed_tasks"), 0);

    let out_packed = dir.join("out-packed");
    let packed_out = screen_ok(manifest, &out_packed, &[common, packed_flags]);
    assert_eq!(stdout_count(&packed_out, "tasks_completed"), count);
    assert_eq!(stdout_count(&packed_out, "packed_tasks"), count);
    assert!(stdout_count(&packed_out, "packed_launches") >= 1);
    assert_summary_parity(&out_seq, &out_packed, count, &[], files);
    (out_seq, out_packed, packed_out)
}

#[track_caller]
fn assert_receipt_completed(receipt: &str, id: &str, seed: usize, extra: &[&str]) {
    assert!(
        receipt.contains(&format!(r#""task_id": "{id}","#)),
        "{receipt}"
    );
    assert!(
        receipt.contains(&format!(r#""seed": {seed},"#)),
        "{receipt}"
    );
    assert!(receipt.contains(r#""status": "completed","#), "{receipt}");
    assert!(receipt.contains(r#""attempts": 1,"#), "{receipt}");
    assert!(
        receipt.contains(r#""evaluations_complete": true,"#),
        "{receipt}"
    );
    for needle in extra {
        assert!(receipt.contains(needle), "missing {needle} in {receipt}");
    }
}

const FIVE_COMPLEX_IDS: [&str; 5] = ["3ptb-a", "1stp", "1hsg", "10gs", "3ptb-b"];

#[track_caller]
fn run_five_complexes_cuda(manifest: &str, out_dir: &Path, policy: &[&str]) -> Output {
    let output = screen_ok(
        manifest,
        out_dir,
        &[policy, &budget("8", "8", "128", "5", "0.5")],
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 5);
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 4);
    assert!(stdout_count(&output, "grid_cache_hits") >= 1);
    for id in FIVE_COMPLEX_IDS {
        assert_task_artifacts(out_dir, id);
    }
    output
}

#[track_caller]
fn task_manifest(out_dir: &Path, id: &str) -> String {
    fs::read_to_string(out_dir.join("tasks").join(id).join("manifest.json")).unwrap()
}

#[track_caller]
fn batch_manifest(out_dir: &Path) -> String {
    fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap()
}

#[track_caller]
fn assert_exit(output: &Output, code: i32) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[track_caller]
fn assert_exit_stderr(output: &Output, code: i32, needle: &str) {
    assert_exit(output, code);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(needle), "missing {needle:?} in:\n{stderr}");
}

#[track_caller]
fn assert_has(haystack: &str, needles: &[&str]) {
    for needle in needles {
        assert!(haystack.contains(needle), "missing {needle} in {haystack}");
    }
}

#[track_caller]
fn manifest_field_line<'a>(text: &'a str, key: &str) -> &'a str {
    let prefix = format!(r#""{key}":"#);
    text.lines()
        .find(|line| line.trim_start().starts_with(&prefix))
        .unwrap_or_else(|| panic!("missing {key} in {text}"))
        .trim()
}

fn batch_stats_object(batch: &str) -> Vec<(String, Value)> {
    let mut root =
        json_min::into_object(Parser::screen(batch).parse_document().unwrap(), "manifest").unwrap();
    json_min::into_object(json_min::take(&mut root, "batches").unwrap(), "batches").unwrap()
}

fn batch_stat_u64(stats: &mut Vec<(String, Value)>, key: &str) -> u64 {
    match json_min::take(stats, key).unwrap() {
        Value::Uint(n) => n,
        other => panic!("invalid {key}: {other:?}"),
    }
}

fn check_batch_stats(batch: &str, ragged_launches: usize) -> usize {
    let mut stats = batch_stats_object(batch);
    assert_eq!(
        usize::try_from(batch_stat_u64(&mut stats, "ragged_packed_launches")).unwrap(),
        ragged_launches
    );
    assert_eq!(batch_stat_u64(&mut stats, "workspace_reuses"), 0);
    usize::try_from(batch_stat_u64(&mut stats, "max_tasks")).unwrap()
}

fn receipt_lines(batch: &str) -> Vec<&str> {
    batch
        .lines()
        .filter(|line| line.trim_start().starts_with(r#"{ "task_id":"#))
        .collect()
}

#[test]
fn batch_counts_are_independent_of_field_order_and_extra_metrics() {
    let batch = r#"{"batches":{"workspace_reuses":0,"ragged_packed_launches":12,"max_tasks":16,"other":2}}"#;
    assert_eq!(check_batch_stats(batch, 12), 16);
}

fn stdout_count(output: &Output, name: &str) -> usize {
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap_or_else(|| panic!("missing {name} in {text}"))
        .parse()
        .unwrap()
}

type SummaryRow = std::collections::BTreeMap<String, String>;

/// Rows of `batch_summary.tsv` keyed by column name.
fn summary_rows(dir: &Path) -> Vec<SummaryRow> {
    support::tsv(dir.join("batch_summary.tsv"))
}

const TASK_ARTIFACTS: [&str; 3] = ["scores.tsv", "poses.sdf", "poses.pdbqt"];
const PARITY_FIELDS: [&str; 4] = [
    "task_id",
    "best_reported_score",
    "total_evaluations",
    "modes_written",
];
const FOUR_BUCKETS: [&str; 4] = ["le16_t0-2", "17-32_t3-7", "33-64_t8-15", "33-64_t16+"];

#[track_caller]
fn assert_task_files_eq(left: &Path, right: &Path, id: &str, files: &[&str]) {
    for name in files {
        let path = Path::new("tasks").join(id).join(name);
        assert_eq!(
            fs::read(left.join(&path)).unwrap(),
            fs::read(right.join(&path)).unwrap(),
            "{} vs {} task {id} {name}",
            left.display(),
            right.display()
        );
    }
}

#[track_caller]
fn assert_row_fields_eq(left: &SummaryRow, right: &SummaryRow, fields: &[&str], context: &str) {
    for field in fields {
        assert_eq!(left[*field], right[*field], "{context}: {field}");
    }
}

#[track_caller]
fn assert_summary_parity(
    left: &Path,
    right: &Path,
    expected_len: usize,
    extra_fields: &[&str],
    files: &[&str],
) {
    let left_rows = summary_rows(left);
    let right_rows = summary_rows(right);
    assert_eq!(
        (left_rows.len(), right_rows.len()),
        (expected_len, expected_len)
    );
    for (a, b) in left_rows.iter().zip(&right_rows) {
        let id = &a["task_id"];
        assert_row_fields_eq(a, b, &PARITY_FIELDS, id);
        assert_row_fields_eq(a, b, extra_fields, id);
        assert_task_files_eq(left, right, id, files);
    }
}

#[track_caller]
fn assert_buckets_present(batch: &str, context: &str) {
    for bucket in FOUR_BUCKETS {
        assert!(
            batch.contains(&format!("\"bucket\": \"{bucket}\"")),
            "missing bucket {bucket} in {context}"
        );
    }
}

const fn budget(
    exhaustiveness: &'static str,
    mc_steps: &'static str,
    local_evals: &'static str,
    num_modes: &'static str,
    spacing: &'static str,
) -> [&'static str; 10] {
    [
        "--exhaustiveness",
        exhaustiveness,
        "--mc-steps",
        mc_steps,
        "--local-evals",
        local_evals,
        "--num-modes",
        num_modes,
        "--spacing",
        spacing,
    ]
}

const FAST: [&str; 10] = budget("2", "3", "32", "3", "1.0");

/// Resident warp-mapped search shared by the ragged-MC parity tests.
const RESIDENT_WARP: [&str; 11] = [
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
];

#[test]
fn cpu_screen_records_resolved_thread_budget_without_changing_task_identity() {
    let dir = Scratch::new("ferrumdock-screen-cpu-budget");
    let manifest = single_task_manifest(&dir.0);
    let mut task_manifests = Vec::new();
    for (name, extra, threads, source) in [
        ("auto", &[][..], 1, "slurm-cpus-per-task"),
        ("override", &["--cpu-threads", "2"][..], 2, "explicit"),
    ] {
        let out_dir = dir.0.join(name);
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
        assert_success(&output);
        let batch = batch_manifest(&out_dir);
        let task = task_manifest(&out_dir, "a");
        for artifact in [&batch, &task] {
            assert!(artifact.contains(&format!("    \"cpu_threads\": {threads},")));
            assert!(artifact.contains(&format!("    \"cpu_threads_source\": \"{source}\",")));
        }
        task_manifests.push(task);
    }
    assert_eq!(
        manifest_field_line(&task_manifests[0], "config_sha256"),
        manifest_field_line(&task_manifests[1], "config_sha256")
    );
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
    let dir = Scratch::new("ferrumdock-screen-legacy-preset");
    // Keep the CPU fixture grid small while exercising all scientific defaults.
    let sample = format!(
        r#"{{"task_id": "sample", "receptor": "{}", "ligand": "{}",
             "box": {{"center": [-1.8555, 14.366, 16.748], "size": [8, 8, 8]}}}}"#,
        complex_file("3ptb", "receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
    );
    let manifest = write_manifest(&dir.0, &[sample]);
    let default_dir = dir.0.join("default");
    let preset_dir = dir.0.join("preset");
    for (out_dir, options) in [
        (&default_dir, &["--cpu-threads", "1"][..]),
        (&preset_dir, &["--cpu-threads", "1", "--preset", "legacy@1"]),
    ] {
        let output = screen(&manifest, out_dir, options);
        assert_success(&output);
        assert_eq!(stdout_count(&output, "tasks_completed"), 1);
        assert_task_artifacts(out_dir, "sample");

        let report = batch_manifest(out_dir);
        assert_eq!(
            report.contains("\"preset\": \"legacy@1\""),
            out_dir == &preset_dir
        );
        let manifest = task_manifest(out_dir, "sample");
        assert!(report.contains("\"refine_direct\": \"none\","));
        assert_has(
            &manifest,
            &[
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
            ],
        );
    }
    assert_task_files_eq(&default_dir, &preset_dir, "sample", &TASK_ARTIFACTS);
    let identity = |dir: &Path| {
        let m = task_manifest(dir, "sample");
        (
            manifest_field_line(&m, "run_id").to_owned(),
            manifest_field_line(&m, "config_sha256").to_owned(),
        )
    };
    assert_eq!(identity(&default_dir), identity(&preset_dir));
    let mut default_rows = summary_rows(&default_dir);
    let mut preset_rows = summary_rows(&preset_dir);
    default_rows[0].remove("total_ms");
    preset_rows[0].remove("total_ms");
    assert_eq!(default_rows, preset_rows);
}

#[test]
fn screen_legacy_preset_respects_cli_and_task_overrides() {
    let dir = Scratch::new("ferrumdock-screen-legacy-preset-overrides");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("inherited", "3ptb", ""),
            task(
                "overridden",
                "3ptb",
                r#", "seed": 29, "mc_steps": 2, "local_evals": 24, "num_modes": 1"#,
            ),
        ],
    );
    let out_dir = dir.0.join("out");
    let output = screen_fast_ok(
        &manifest,
        &out_dir,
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
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 2);
    let report = batch_manifest(&out_dir);
    assert!(report.contains("\"optimizer\": \"opt01\""));
    assert!(report.contains("\"scoring_profile\": \"vinardo\""));
    for (id, seed, proposals, evaluations, modes) in
        [("inherited", 17, 6, 32, 3), ("overridden", 29, 4, 24, 1)]
    {
        assert_task_artifacts(&out_dir, id);
        assert_has(
            &task_manifest(&out_dir, id),
            &[
                &format!("\"seed\": {seed},"),
                "\"chains_requested\": 2,",
                &format!("\"mc_proposals_requested\": {proposals},"),
                &format!("\"local_max_evaluations\": {evaluations},"),
                &format!("\"num_modes_requested\": {modes},"),
            ],
        );
    }
}

#[test]
fn screen_rejects_invalid_preset_requests_before_opening_manifest() {
    let dir = Scratch::new("ferrumdock-screen-invalid-preset");
    let manifest = dir.0.join("missing.json");
    let out_dir = dir.0.join("out");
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
        rejected_options(manifest.to_str().unwrap(), &out_dir, options, diagnostic);
    }
}

#[test]
fn cpu_screen_builds_each_receptor_grid_once_and_isolates_task_outputs() {
    let dir = Scratch::new("ferrumdock-screen-reuse");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("a", "3ptb", r#", "seed": 1"#),
            task("b", "3ptb", r#", "seed": 2"#),
            task("c", "3ptb", r#", "seed": 3, "num_modes": 2"#),
        ],
    );
    let out_dir = dir.0.join("out");
    let output = screen_fast_ok(&manifest, &out_dir, &["--optimizer", "opt01"]);
    assert_eq!(stdout_count(&output, "tasks_total"), 3);
    assert_eq!(stdout_count(&output, "tasks_completed"), 3);
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 1);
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
    let task_c = task_manifest(&out_dir, "c");
    assert!(task_c.contains("\"seed\": 3"));
    assert!(task_c.contains("\"num_modes\": 2"));
    assert!(task_c.contains("\"scoring_profile\": \"vina\""));
    // Shared grid time is charged to the miss task only.
    let mut task_total_sum = 0.0;
    for row in &rows {
        let manifest = task_manifest(&out_dir, &row["task_id"]);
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
    let batch = batch_manifest(&out_dir);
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
    let single = dir.0.join("single");
    let (receptor, ligand, box_json) = (
        complex_file("3ptb", "receptor.fdmol"),
        complex_file("3ptb", "ligand.fdmol"),
        complex_file("3ptb", "box.json"),
    );
    let inputs = [
        "dock",
        "--receptor",
        &receptor,
        "--ligand",
        &ligand,
        "--box-json",
        &box_json,
        "--out-dir",
        single.to_str().unwrap(),
        "--seed",
        "2",
    ];
    let dock = bin(&[&inputs[..], &FAST, &["--optimizer", "opt01"]].concat());
    assert!(dock.status.success());
    assert_eq!(
        fs::read_to_string(single.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_dir.join("tasks/b/poses.pdbqt")).unwrap()
    );

    // Existing artifacts are protected unless --overwrite is given.
    assert_exit_stderr(&screen(&manifest, &out_dir, &FAST), 2, "--overwrite");
    screen_fast_ok(&manifest, &out_dir, &["--overwrite"]);
}

/// Two completing tasks around a `no_valid_pose` and a preparation failure.
fn mixed_manifest(dir: &Path) -> String {
    write_manifest(
        dir,
        &[
            task("good-1", "3ptb", ""),
            tiny_task(),
            entry_3ptb("missing", "no-such-receptor.fdmol"),
            // Same prepared inputs and box, another seed.
            task("good-2", "3ptb", r#", "seed": 9"#),
        ],
    )
}

#[test]
fn cpu_screen_isolates_failed_tasks_and_reports_nonzero_exit() {
    let dir = Scratch::new("ferrumdock-screen-partial");
    let manifest = mixed_manifest(&dir.0);
    let out_dir = dir.0.join("out");
    let output = screen(&manifest, &out_dir, &FAST);
    // Exit 1 because tasks failed, yet the batch files are written.
    assert_exit(&output, 1);
    assert_has(
        &String::from_utf8_lossy(&output.stderr),
        &[
            "task tiny: failed (no_valid_pose)",
            "task missing: failed (preparation)",
            "2 of 4 tasks did not complete",
        ],
    );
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
    let tiny_manifest = task_manifest(&out_dir, "tiny");
    assert!(tiny_manifest.contains("\"status\": \"no_valid_pose\""));
    // Search work spent before the failure stays visible in the batch records.
    let tiny_evals: u64 = by_id("tiny")["total_evaluations"].parse().unwrap();
    assert!(tiny_evals > 0, "{tiny_evals}");
    assert!(
        tiny_manifest.contains(&format!("\"total_evaluations\": {tiny_evals}")),
        "{tiny_manifest}"
    );
    assert!(!out_dir.join("tasks/missing").exists());
    let batch = batch_manifest(&out_dir);
    assert!(batch.contains("\"tasks_total\": 4"));
    assert!(batch.contains("\"completed\": 2"));
    assert!(batch.contains("\"failed\": 2"));
    assert!(batch.contains("\"pipeline_drained\": true"));
    assert!(batch.contains("\"credits_released\": true"));
    assert!(batch.contains(&format!("\"total_evaluations\": {tiny_evals}")));
}

#[test]
fn cpu_screen_overwrite_never_leaves_stale_completion_artifacts() {
    let dir = Scratch::new("ferrumdock-screen-stale");
    let out_dir = dir.0.join("out");
    let small_box = r#", "box": {"center": [-1.8555, 14.366, 16.748], "size": [0.5, 0.5, 0.5]}"#;
    let inline = |id: &str, receptor: &str, boxed: bool| {
        let box_part = if boxed {
            small_box.trim_start_matches(", ").to_owned()
        } else {
            format!(r#""box_json": "{}""#, complex_file("3ptb", "box.json"))
        };
        entry(
            id,
            receptor,
            &complex_file("3ptb", "ligand.fdmol"),
            &box_part,
        )
    };
    let receptor = complex_file("3ptb", "receptor.fdmol");

    let first = write_manifest(
        &dir.0,
        &[
            inline("t1", &receptor, false),
            inline("t1_small", &receptor, false),
        ],
    );
    screen_fast_ok(&first, &out_dir, &[]);
    assert_task_artifacts(&out_dir, "t1");
    assert_task_artifacts(&out_dir, "t1_small");

    let missing = complex_file("3ptb", "no-such-receptor.fdmol");
    let second = write_manifest(
        &dir.0,
        &[
            inline("t1", &missing, false),
            inline("t1_small", &receptor, true),
        ],
    );
    assert_exit(&screen_fast(&second, &out_dir, &["--overwrite"]), 1);
    let t1 = out_dir.join("tasks/t1");
    assert!(!t1.join("manifest.json").exists());
    assert!(!t1.join("poses.pdbqt").exists());
    let small = out_dir.join("tasks/t1_small");
    assert!(!small.join("poses.pdbqt").exists());
    assert!(!small.join("poses.sdf").exists());
    let small_manifest = fs::read_to_string(small.join("manifest.json")).unwrap();
    assert!(small_manifest.contains("\"status\": \"no_valid_pose\""));
}

#[test]
fn cpu_screen_evicts_grids_cleanly_under_a_bounded_cache() {
    let dir = Scratch::new("ferrumdock-screen-evict");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("p1", "3ptb", ""),
            task("s1", "1stp", ""),
            task("p2", "3ptb", r#", "seed": 4"#),
        ],
    );
    let out_dir = dir.0.join("out");
    let output = screen_fast_ok(
        &manifest,
        &out_dir,
        &["--grid-cache-entries", "1", "--max-inflight", "1"],
    );
    // One resident grid and one task in flight: every task rebuilds its grid.
    assert_eq!(stdout_count(&output, "tasks_completed"), 3);
    assert_eq!(stdout_count(&output, "grid_cache_misses"), 3);
    assert_eq!(stdout_count(&output, "grid_cache_hits"), 0);
    assert!(stdout_count(&output, "grid_evictions") >= 2);
    for id in ["p1", "s1", "p2"] {
        assert_task_artifacts(&out_dir, id);
    }
}

#[test]
fn screen_rejects_bad_manifests_and_options_before_running_anything() {
    let dir = Scratch::new("ferrumdock-screen-invalid");
    let out_dir = dir.0.join("out");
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
        let path = dir.0.join(format!("{label}.json"));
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
    let good = write_manifest(&dir.0, &[ok_task]);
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
    let missing = dir.0.join("nope.json");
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
    assert_exit_stderr(&bad_device, 1, "CPU fallback is disabled");
    assert!(!out_dir.join("batch_summary.tsv").exists());
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_screen_four_complexes_with_cached_device_grids() {
    let dir = Scratch::new("ferrumdock-screen-gpu");
    let manifest = write_manifest(&dir.0, &five_complex_tasks());
    for (scoring, optimizer) in [("vina", "opt00"), ("vinardo", "opt02")] {
        let out_dir = dir.0.join(format!("out-{scoring}"));
        let output = run_five_complexes_cuda(
            &manifest,
            &out_dir,
            &[
                "--backend",
                "cuda",
                "--optimizer",
                optimizer,
                "--scoring",
                scoring,
            ],
        );
        eprintln!(
            "GPU screen {scoring}/{optimizer}\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
        for id in FIVE_COMPLEX_IDS {
            let manifest = task_manifest(&out_dir, id);
            assert!(manifest.contains("\"cuda_execution\": {"), "{id}");
            assert!(manifest.contains(&format!("\"scoring_profile\": \"{scoring}\"")));
        }
        let cached = task_manifest(&out_dir, "3ptb-b");
        assert!(cached.contains("\"grid_cache\": \"hit\""));
        assert!(cached.contains("\"grid_kernel_ms\": 0.000"));
        assert_eq!(manifest_grid_build_ms(&cached), 0.0);
        let rows = summary_rows(&out_dir);
        assert!(rows
            .iter()
            .all(|r| r["best_reported_score"].parse::<f64>().is_ok()));
        let batch = batch_manifest(&out_dir);
        assert!(batch.contains("\"stage_timing_ms\": {"));
        assert_buckets_present(&batch, &format!("{scoring} batch_manifest.json"));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("cuda_kernel_ms_total = "), "{stdout}");
    }
}

#[test]
fn cpu_screen_multi_complex_buckets_preserve_scientific_effort() {
    let dir = Scratch::new("ferrumdock-screen-buckets");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("p1", "3ptb", r#", "seed": 11"#),
            task("s1", "1stp", r#", "seed": 11"#),
            task("h1", "1hsg", r#", "seed": 11"#),
            task("g1", "10gs", r#", "seed": 11"#),
            task("p2", "3ptb", r#", "seed": 12"#),
        ],
    );
    let out_dir = dir.0.join("out");
    screen_fast_ok(&manifest, &out_dir, &[]);
    let batch = batch_manifest(&out_dir);
    assert_buckets_present(&batch, "batch_manifest.json");
    assert!(batch.contains("\"grid_cache_hits\": 1, \"grid_cache_misses\": 1"));
}

#[test]
fn screen_validates_device_ordinals_before_running_anything() {
    let dir = Scratch::new("ferrumdock-screen-device-ordinals");
    let out = dir.0.join("out");
    let manifest = single_task_manifest(&dir.0);
    for (extra, needle) in [
        (&["--devices", "0,0"][..], "duplicate"),
        (&["--devices", "-1"], "negative"),
        (&["--devices", "0,-2"], "negative"),
        (&["--devices", ""], "comma-separated integers"),
        (&["--devices", "0,,1"], "comma-separated integers"),
        (&["--devices", "a"], "comma-separated integers"),
        (&["--devices", "99999999999"], "comma-separated integers"),
        (
            &["--devices", "0", "--device-ordinal", "0"],
            "mutually exclusive",
        ),
        (&["--devices"], "missing value"),
        // Valid list but not a CUDA run: rejected rather than ignored.
        (&["--devices", "0"], "only to --backend cuda"),
        (&["--devices", "0,1"], "only to --backend cuda"),
    ] {
        let args = [&["--seed", "1"][..], extra].concat();
        rejected_options(&manifest, &out, &args, needle);
    }
    for (devices, needle) in [
        ("0,0", "duplicate"),
        ("0,", "comma-separated integers"),
        ("-1,0", "negative"),
    ] {
        rejected_options(
            &manifest,
            &out,
            &["--backend", "cuda", "--devices", devices],
            needle,
        );
    }
    rejected_options(
        &manifest,
        &out,
        &[
            "--backend",
            "cuda",
            "--devices",
            "0,1",
            "--device-ordinal",
            "0",
        ],
        "mutually exclusive",
    );
}

#[track_caller]
fn rejected_options(manifest: &str, out: &Path, flags: &[&str], needle: &str) {
    assert_exit_stderr(&screen(manifest, out, flags), 2, needle);
    assert!(!out.exists(), "{flags:?} created outputs");
}

#[test]
fn multi_device_execution_errors_come_after_every_usage_error() {
    let dir = Scratch::new("ferrumdock-screen-device-order");
    let out = dir.0.join("out");
    let manifest = single_task_manifest(&dir.0);
    let multi = &["--backend", "cuda", "--devices", "0,999"][..];
    for (flag, value, missing) in [
        ("--out-dir", out.to_str().unwrap(), "--manifest"),
        ("--manifest", manifest.as_str(), "--out-dir"),
    ] {
        let output = bin(&[&["screen"][..], multi, &[flag, value]].concat());
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(missing));
    }
    for (flag, value, needle) in [
        ("--optimizer", "nope", "--optimizer"),
        ("--local-evals", "0", "--local-evals"),
        ("--bogus", "1", "unknown option"),
    ] {
        rejected_options(&manifest, &out, &[multi, &[flag, value]].concat(), needle);
    }
    // Check CLI and manifest overrides on both single and multi-device paths.
    let backends = [&["--backend", "cuda"][..], multi];
    for flags in backends {
        rejected_options(
            &manifest,
            &out,
            &[flags, &["--local-evals", "4294967296"]].concat(),
            "local_evals",
        );
    }
    let bad = write_manifest(
        &dir.0,
        &[task("a", "3ptb", r#", "local_evals": 4294967296"#)],
    );
    for flags in backends {
        rejected_options(&bad, &out, flags, "local_evals");
    }
    // Restore the valid manifest: only this request reaches CUDA discovery.
    let output = screen(&single_task_manifest(&dir.0), &out, multi);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("not visible") || stderr.contains("device discovery failed"),
        "{stderr}"
    );
    assert!(!out.exists());
}

#[test]
fn screen_prefetch_preserves_task_results_and_reports_resolved_budgets() {
    let dir = Scratch::new("ferrumdock-screen-prefetch");
    let manifest = write_manifest(&dir.0, &seeded_tasks(&["a", "b", "c"]));
    let serial = dir.0.join("serial");
    let overlapped = dir.0.join("overlapped");
    screen_fast_ok(&manifest, &serial, &[]);
    let b = screen_fast_ok(
        &manifest,
        &overlapped,
        &[
            "--prep-prefetch",
            "--max-inflight",
            "1",
            "--host-budget-mib",
            "512",
            "--device-budget-mib",
            "1024",
        ],
    );
    assert_eq!(stdout_count(&b, "tasks_completed"), 3);
    for id in ["a", "b", "c"] {
        assert_task_files_eq(&serial, &overlapped, id, &["poses.pdbqt"]);
    }
    let report = batch_manifest(&overlapped);
    assert!(report.contains("\"prep_prefetch\": true"));
    assert!(report.contains("\"host_budget_bytes\": 536870912"));
    assert!(report.contains("\"device_budget_bytes\": 1073741824"));
}

/// Checks that `dir` holds exactly the tasks a, b, c, d, completed in order with
/// nonzero work, seeds 1..4, and an integer `device_ordinal` that agrees between
/// each batch row and its native task manifest. Returns the ordinals per task.
#[track_caller]
fn assert_ordered_task_identity(dir: &Path) -> Vec<u32> {
    const IDS: [&str; 4] = ["a", "b", "c", "d"];
    let rows = summary_rows(dir);
    let body = fs::read_to_string(dir.join("batch_manifest.json")).unwrap();
    let Value::Object(root) = Parser::new(&body).parse_document().unwrap() else {
        panic!("batch manifest is not an object");
    };
    let Some((_, Value::Array(tasks))) = root.iter().find(|(k, _)| k == "tasks") else {
        panic!("batch manifest has no tasks array");
    };
    assert_eq!((rows.len(), tasks.len()), (4, 4));
    let mut ordinals = Vec::new();
    for (index, id) in IDS.iter().enumerate() {
        let Value::Object(fields) = &tasks[index] else {
            panic!("task {id} is not an object");
        };
        let get = |key: &str| match fields.iter().find(|(k, _)| k == key) {
            Some((_, value)) => value,
            None => panic!("task {id}: missing {key}"),
        };
        let number = |key: &str| match get(key) {
            Value::Number(x) if x.fract() == 0.0 && *x >= 0.0 => *x as u64,
            other => panic!("task {id}: {key} is not a non-negative integer: {other:?}"),
        };
        let text = |key: &str| match get(key) {
            Value::String(s) => s.clone(),
            other => panic!("task {id}: {key} is not a string: {other:?}"),
        };
        let (row, run) = (&rows[index], task_manifest(dir, id));
        assert_eq!(
            (row["task_id"].as_str(), text("task_id").as_str()),
            (*id, *id)
        );
        assert_eq!(
            (row["status"].as_str(), text("status").as_str()),
            ("completed", "completed")
        );
        assert!(number("modes_written") > 0 && number("total_evaluations") > 0);
        assert_eq!(row["modes_written"], number("modes_written").to_string());
        assert_eq!(
            row["total_evaluations"],
            number("total_evaluations").to_string()
        );
        let seed = index as u64 + 1;
        assert_eq!(number("seed"), seed);
        assert_eq!(manifest_ms(&run, "seed"), seed as f64);
        let ordinal = number("device_ordinal");
        assert!(ordinal < 2, "task {id}: ordinal {ordinal}");
        assert_eq!(manifest_ms(&run, "device_ordinal"), ordinal as f64);
        ordinals.push(ordinal as u32);
    }
    ordinals
}

#[test]
#[ignore = "requires two visible NVIDIA CUDA devices"]
fn live_two_device_screen_preserves_task_identity() {
    let dir = Scratch::new("ferrumdock-screen-two-devices");
    let manifest = write_manifest(&dir.0, &seeded_tasks(&["a", "b", "c", "d"]));
    let out = dir.0.join("out");
    let output = screen_fast_ok(
        &manifest,
        &out,
        &["--backend", "cuda", "--devices", "0,1", "--prep-prefetch"],
    );
    assert_eq!(stdout_count(&output, "tasks_completed"), 4);
    let batch = batch_manifest(&out);
    assert!(batch.contains("\"device_ordinals\": [0, 1]"));
    assert!(batch.contains("\"device_ordinal\": 0"));
    assert!(batch.contains("\"device_ordinal\": 1"));
    for id in ["a", "b", "c", "d"] {
        assert_task_artifacts(&out, id);
    }
    let static_ordinals = assert_ordered_task_identity(&out);
    // Only the static split must use both devices; dynamic routing with
    // max-inflight=1 may legitimately favour one.
    for ordinal in [0, 1] {
        assert!(static_ordinals.contains(&ordinal), "{static_ordinals:?}");
    }
    let dynamic = dir.0.join("dynamic");
    screen_fast_ok(
        &manifest,
        &dynamic,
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
    );
    assert!(batch_manifest(&dynamic).contains(r#""routing": "dynamic-work-queue""#));
    let dynamic_ordinals = assert_ordered_task_identity(&dynamic);
    // Compare on the actual ordinal for each task. Different GPU models can
    // legitimately produce different floating-point trajectories.
    let mut compared = 0;
    for ordinal in [0u32, 1] {
        let single = dir.0.join(format!("ordinal-{ordinal}"));
        screen_fast_ok(
            &manifest,
            &single,
            &[
                "--backend",
                "cuda",
                "--device-ordinal",
                &ordinal.to_string(),
                "--max-inflight",
                "1",
            ],
        );
        assert_eq!(assert_ordered_task_identity(&single), [ordinal; 4]);
        for (schedule, assigned) in [(&out, &static_ordinals), (&dynamic, &dynamic_ordinals)] {
            for (id, _) in ["a", "b", "c", "d"]
                .into_iter()
                .zip(assigned)
                .filter(|(_, o)| **o == ordinal)
            {
                assert_task_files_eq(schedule, &single, id, &TASK_ARTIFACTS);
                compared += 1;
            }
        }
    }
    assert_eq!(
        compared, 8,
        "every task in both schedules has one reference"
    );
}

#[test]
fn output_worker_drains_before_batch_publication() {
    let dir = Scratch::new("ferrumdock-screen-output-worker");
    let manifest = write_manifest(&dir.0, &seeded_tasks(&["a", "b", "c"]));
    let out = dir.0.join("out");
    screen_fast_ok(
        &manifest,
        &out,
        &["--prep-prefetch", "--output-worker", "--max-inflight", "2"],
    );
    let batch = batch_manifest(&out);
    assert!(batch.contains("\"output_worker\": true"));
    assert!(batch.contains("\"pipeline_drained\": true"));
    assert!(batch.contains("\"credits_released\": true"));
    for id in ["a", "b", "c"] {
        assert_task_artifacts(&out, id);
    }
}

#[test]
fn failed_preparation_under_output_worker_backpressure_keeps_batch_files() {
    let dir = Scratch::new("ferrumdock-screen-prep-backpressure");
    let missing = |id: &str| entry_3ptb(id, "no-such-receptor.fdmol");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("good-1", "3ptb", ""),
            missing("bad-1"),
            missing("bad-2"),
            task("good-2", "3ptb", r#", "seed": 9"#),
            missing("bad-3"),
        ],
    );
    let out = dir.0.join("out");
    let output = screen_fast(
        &manifest,
        &out,
        &["--prep-prefetch", "--output-worker", "--max-inflight", "2"],
    );
    assert_exit(&output, 1);
    assert_eq!(stdout_count(&output, "tasks_completed"), 2);
    assert_eq!(stdout_count(&output, "tasks_failed"), 3);
    let rows = summary_rows(&out);
    assert_eq!(rows.len(), 5);
    for id in ["bad-1", "bad-2", "bad-3"] {
        let row = rows.iter().find(|r| r["task_id"] == id).unwrap();
        assert_eq!(row["failure_kind"], "preparation");
    }
    assert!(batch_manifest(&out).contains("\"credits_released\": true"));
}

#[test]
fn cpu_manifest_reports_no_cuda_devices() {
    let dir = Scratch::new("ferrumdock-screen-cpu-devices");
    let manifest = single_task_manifest(&dir.0);
    let out = dir.0.join("out");
    screen_fast_ok(&manifest, &out, &[]);
    let batch = batch_manifest(&out);
    assert!(batch.contains("\"devices\": 0,"), "{batch}");
    assert!(batch.contains("\"device_ordinals\": [],"), "{batch}");
    assert!(batch.contains("\"routing\": \"cpu\""), "{batch}");
    assert!(batch.contains("\"cuda_kernels\": \"none\""), "{batch}");
    assert!(!batch.contains("\"ptx_source\""), "{batch}");
    let task = task_manifest(&out, "a");
    assert!(!task.contains("\"cuda_kernels\""), "{task}");
    assert!(task.contains("\"cuda_execution\": null"), "{task}");
}

#[test]
fn resident_and_ragged_mc_validate_before_io() {
    let dir = Scratch::new("fd-invalid-screen-mc");
    let out = dir.0.join("out");
    let missing = dir.0.join("missing");
    let reject =
        |flags: &[&str], needle| rejected_options(missing.to_str().unwrap(), &out, flags, needle);
    for (flags, expected) in [
        (
            &["--backend", "cpu", "--resident-mc"][..],
            "requires --backend cuda",
        ),
        (
            &["--backend", "cuda", "--optimizer", "opt02", "--resident-mc"],
            "supports only --optimizer opt00 or opt01",
        ),
        (
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--mc-steps",
                "4294967295",
            ],
            "u32 device limit",
        ),
    ] {
        reject(flags, expected);
    }
    let cases: &[&[&str]] = &[
        &["--backend", "cpu"],
        &["--backend", "cuda", "--cuda-mapping", "block"],
        &["--backend", "cuda", "--optimizer", "opt01"],
        &["--backend", "cuda", "--search-strategy", "lga"],
        &["--backend", "cuda", "--cuda-mapping", "warp"],
    ];
    for flags in cases {
        let args = [&["--ragged-mc"][..], flags].concat();
        reject(&args, "--ragged-mc");
        for flag in [
            "--reuse-workspaces",
            "--dynamic-slots",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
        ] {
            let args = [&[flag][..], flags].concat();
            reject(&args, flag);
        }
    }
    for (opt, trial) in [
        ("opt00", "1"),
        ("opt01", "normalized-8"),
        ("opt01", "0"),
        ("opt01", "normalized-01"),
    ] {
        reject(
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--optimizer",
                opt,
                "--opt01-trial",
                trial,
            ],
            "--opt01-trial",
        );
    }
    for extra in [
        &[][..],
        &["--optimizer", "opt01"],
        &["--optimizer", "opt01", "--ragged-mc"],
    ] {
        let flags = [
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--ordered-pair-gradients",
            ][..],
            extra,
        ]
        .concat();
        reject(&flags, "--ordered-pair-gradients");
    }
    reject(
        &[
            "--backend",
            "cuda",
            "--resident-mc",
            "--ragged-mc",
            "--reuse-workspaces",
        ],
        "--reuse-workspaces",
    );
    for (flags, expected) in [
        (
            &[
                "--backend",
                "cuda",
                "--resident-mc",
                "--optimizer",
                "opt00",
                "--ordered-pair-gradients",
                "--ragged-mc",
                "--staged-opt00-workspace",
            ][..],
            "--staged-opt00-workspace",
        ),
        (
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
            "--staged-opt00-workspace",
        ),
        (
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
            "--staged-opt00-workspace",
        ),
    ] {
        reject(flags, expected);
    }
    for bad_warps in ["1", "2", "8", "legacy", ""] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .env("FD_CUDA_MC_WARPS_PER_BLOCK", bad_warps)
            .args([
                "screen",
                "--manifest",
                missing.to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                "--backend",
                "cuda",
                "--resident-mc",
                "--optimizer",
                "opt00",
                "--ordered-pair-gradients",
                "--staged-opt00-workspace",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "warps={bad_warps}");
        assert!(!out.exists(), "warps={bad_warps}");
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
    let dir = Scratch::new("ferrumdock-screen-resident-budget");
    let manifest = write_manifest(
        &dir.0,
        &[task("large", "3ptb", r#", "mc_steps": 4294967295"#)],
    );
    let output = screen(
        &manifest,
        &dir.0.join("out"),
        &["--backend", "cuda", "--resident-mc"],
    );
    assert_exit_stderr(&output, 2, "u32 device limit");
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_gpu_screen_four_complexes_resident_mc_with_cached_device_grids() {
    let dir = Scratch::new("ferrumdock-screen-gpu-resident");
    let manifest = write_manifest(&dir.0, &five_complex_tasks());
    let out = dir.0.join("out");
    run_five_complexes_cuda(
        &manifest,
        &out,
        &["--backend", "cuda", "--resident-mc", "--overwrite"],
    );
    for id in FIVE_COMPLEX_IDS {
        assert_rust_ptx(&task_manifest(&out, id));
    }
    let batch = batch_manifest(&out);
    assert!(batch.contains("\"resident_mc\": true"));
    assert_rust_ptx(&batch);
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_homogeneous_batch_packed_matches_sequential() {
    for (label, extra) in [("host", &[][..]), ("resident", &["--resident-mc"][..])] {
        let dir = Scratch::new(&format!("ferrumdock-screen-gpu-homo-{label}"));
        let tasks: Vec<String> = (100u64..116)
            .map(|s| task(&format!("3ptb-{s}"), "3ptb", &format!(r#", "seed": {s}"#)))
            .collect();
        let manifest = write_manifest(&dir.0, &tasks);
        let common = [
            &["--backend", "cuda"][..],
            &budget("4", "6", "64", "5", "0.5"),
            extra,
        ]
        .concat();
        let (_, out_packed, _) = assert_packed_matches_seq(
            &manifest,
            &dir.0,
            &common,
            &["--max-inflight", "16"],
            16,
            &[],
        );
        assert_rust_ptx(&batch_manifest(&out_packed));
        assert_rust_ptx(&task_manifest(&out_packed, "3ptb-100"));
    }
}

#[test]
fn screen_auto_budget_scales_per_ligand_in_manifest() {
    let dir = Scratch::new("ferrumdock-screen-cpu-auto-screen");
    let manifest = write_manifest(
        &dir.0,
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
    let out_dir = dir.0.join("out");
    let out = screen_ok(
        &manifest,
        &out_dir,
        &[&[
            "--backend",
            "cpu",
            "--cpu-threads",
            "4",
            "--exhaustiveness",
            "1",
            "--spacing",
            "0.5",
        ]],
    );
    assert_eq!(stdout_count(&out, "tasks_completed"), 2);
    let m_3ptb = task_manifest(&out_dir, "t_3ptb");
    assert!(
        m_3ptb.contains("\"mc_proposals_requested\": 45"),
        "{m_3ptb}"
    );
    assert!(
        m_3ptb.contains("\"local_max_evaluations\": 128"),
        "{m_3ptb}"
    );
    let m_1stp = task_manifest(&out_dir, "t_1stp");
    assert!(
        m_1stp.contains("\"mc_proposals_requested\": 112"),
        "{m_1stp}"
    );
    assert!(
        m_1stp.contains("\"local_max_evaluations\": 192"),
        "{m_1stp}"
    );
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_concurrent_distinct_ligands_resident_mc_matches_sequential() {
    let dir = Scratch::new("ferrumdock-screen-gpu-concurrent-distinct");
    let manifest = concurrent_distinct_manifest(&dir.0);
    let common = [
        &["--backend", "cuda", "--resident-mc"][..],
        &budget("8", "6", "128", "5", "0.5"),
        &["--grid-cache-entries", "4"],
    ]
    .concat();
    assert_packed_matches_seq(
        &manifest,
        &dir.0,
        &common,
        &[
            "--max-inflight",
            "16",
            "--output-worker",
            "--reuse-workspaces",
        ],
        5,
        &["poses.pdbqt"],
    );
}

fn concurrent_distinct_manifest(dir: &Path) -> String {
    // Retire a stream early; another has multiple suffix chunks to refill.
    write_manifest(
        dir,
        &[
            task("3ptb", "3ptb", r#", "seed": 42, "mc_steps": 36"#),
            task("short", "3ptb", r#", "seed": 17, "mc_steps": 1"#),
            task("1stp", "1stp", r#", "seed": 43"#),
            task("10gs", "10gs", r#", "seed": 44"#),
            task("1hsg", "1hsg", r#", "seed": 45"#),
        ],
    )
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_ordered_distinct_ligands_match_sequential() {
    let dir = Scratch::new("ferrumdock-screen-gpu-ordered-distinct");
    let input = concurrent_distinct_manifest(&dir.0);
    let solo = dir.0.join("solo");
    let mixed = dir.0.join("mixed");
    let common = [
        "--backend",
        "cuda",
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
        "--grid-cache-entries",
        "4",
    ];
    for (out, flags) in [
        (&solo, &["--max-inflight", "1"][..]),
        (
            &mixed,
            &[
                "--max-inflight",
                "16",
                "--output-worker",
                "--reuse-workspaces",
            ][..],
        ),
    ] {
        let run = screen_ok(
            &input,
            out,
            &[&common, &budget("8", "6", "128", "5", "0.5"), flags],
        );
        assert_eq!(stdout_count(&run, "tasks_completed"), 5);
        assert_eq!(stdout_count(&run, "packed_tasks"), 5);
    }
    let baseline = summary_rows(&solo);
    let rows = summary_rows(&mixed);
    assert_eq!((baseline.len(), rows.len()), (5, 5));
    for (a, b) in baseline.iter().zip(&rows) {
        assert_eq!(a["task_id"], b["task_id"]);
        assert_resident_screen_task_parity(&solo, &mixed, a, b, "ordered distinct");
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_screen_dynamic_slots_refill_without_changing_task_work() {
    let dir = Scratch::new("screen-dynamic-slots");
    // Distinct proposal counts force separate groups sharing a grid. The
    // longer tasks start first; the short tail must still run exactly once.
    let tasks: Vec<_> = (1..=25)
        .rev()
        .map(|n| {
            task(
                &format!("task-{n}"),
                "3ptb",
                &format!(r#", "mc_steps": {n}, "seed": {n}"#),
            )
        })
        .collect();
    let input = write_manifest(&dir.0, &tasks);
    let mut args = [
        &["--backend", "cuda", "--resident-mc", "--max-inflight", "32"][..],
        &budget("8", "6", "64", "5", "0.5"),
    ]
    .concat();
    let baseline = dir.0.join("fifo");
    let dynamic = dir.0.join("dynamic");
    assert_success(&screen(&input, &baseline, &args));
    args.push("--dynamic-slots");
    let output = screen(&input, &dynamic, &args);
    assert_success(&output);
    assert_eq!(stdout_count(&output, "tasks_completed"), tasks.len());
    let mut stats = batch_stats_object(&batch_manifest(&dynamic));
    assert!(batch_stat_u64(&mut stats, "slot_refills") >= 1);
    assert_eq!(batch_stat_u64(&mut stats, "peak_pending_chunks"), 16);
    let wide = dir.0.join("wide");
    args.extend_from_slice(&["--resident-streams", "32"]);
    assert_success(&screen(&input, &wide, &args));
    let mut stats = batch_stats_object(&batch_manifest(&wide));
    assert_eq!(batch_stat_u64(&mut stats, "peak_pending_chunks"), 25);
    assert!(batch_stat_u64(&mut stats, "peak_estimated_workspace_bytes") >= 1);
    let rows = summary_rows(&dynamic);
    assert_eq!(rows.len(), tasks.len());
    for (i, (a, b)) in summary_rows(&baseline).iter().zip(&rows).enumerate() {
        assert_eq!(b["task_id"], format!("task-{}", tasks.len() - i));
        assert_row_fields_eq(a, b, &PARITY_FIELDS, &a["task_id"]);
        assert_task_files_eq(&baseline, &dynamic, &a["task_id"], &["poses.pdbqt"]);
        assert_task_files_eq(&baseline, &wide, &a["task_id"], &["poses.pdbqt"]);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_screen_ordered_gradients_solo_and_packed_replay() {
    let dir = Scratch::new("screen-ordered");
    let tasks = [
        task("a", "1hsg", r#", "seed": 42"#),
        task("b", "1hsg", r#", "seed": 43"#),
    ];
    let input = write_manifest(&dir.0, &tasks);
    for width in ["1", "2"] {
        let out = dir.0.join(width);
        screen_ok(
            &input,
            &out,
            &[
                &[
                    "--backend",
                    "cuda",
                    "--resident-mc",
                    "--optimizer",
                    "opt00",
                    "--ordered-pair-gradients",
                    "--max-inflight",
                    width,
                    "--profile-stages",
                ],
                &budget("9", "5", "64", "5", "0.5"),
            ],
        );
        let batch = batch_manifest(&out);
        assert!(batch.contains(r#""ordered_pair_gradients": true"#));
        let mut root =
            json_min::into_object(Parser::screen(&batch).parse_document().unwrap(), "manifest")
                .unwrap();
        let mut stage_profile = json_min::into_object(
            json_min::take(&mut root, "stage_profile_ms").unwrap(),
            "stage_profile_ms",
        )
        .unwrap();
        let mut workspaces = json_min::into_object(
            json_min::take(&mut root, "resident_workspace_profile").unwrap(),
            "resident_workspace_profile",
        )
        .unwrap();
        assert!(batch_stat_u64(&mut workspaces, "fresh_attempts") > 0);
        assert_eq!(batch_stat_u64(&mut workspaces, "fresh_failures"), 0);
        assert_eq!(batch_stat_u64(&mut workspaces, "rebind_failures"), 0);
        for key in [
            "resident_plan",
            "resident_fresh",
            "resident_setup",
            "resident_workspace",
            "resident_starts",
            "resident_init",
            "resident_tail",
            "resident_submit",
            "resident_wait_snapshot",
            "resident_stream_sync",
            "resident_snapshot_decode",
            "resident_finalize",
        ] {
            match json_min::take(&mut stage_profile, key).unwrap() {
                Value::Number(ms) => assert!(ms.is_finite() && ms >= 0.0, "{key}: {ms}"),
                Value::Uint(_) => {}
                other => panic!("invalid {key}: {other:?}"),
            }
        }
        for id in ["a", "b"] {
            assert!(task_manifest(&out, id).contains("ordered-pair-warp4-per-chain"));
            if width == "2" {
                assert_task_files_eq(&out, &dir.0.join("1"), id, &["poses.pdbqt"]);
            }
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_gpu_screen_staged_opt00_workspace_matches_ordered_parity() {
    let dir = Scratch::new("screen-staged-opt00-parity");
    let tasks = [
        task("a", "1hsg", r#", "seed": 42"#),
        task("b", "3ptb", r#", "seed": 43"#),
        task("c", "1hsg", r#", "seed": 44"#),
    ];
    let input = write_manifest(&dir.0, &tasks);
    let ordered = dir.0.join("ordered");
    let staged = dir.0.join("staged");
    let common = [
        "--backend",
        "cuda",
        "--resident-mc",
        "--optimizer",
        "opt00",
        "--ordered-pair-gradients",
        "--max-inflight",
        "4",
        "--reuse-workspaces",
        "--grid-cache-entries",
        "4",
    ];
    for (out, extra) in [
        (&ordered, &[][..]),
        (&staged, &["--staged-opt00-workspace"][..]),
    ] {
        let flags = [&common[..], extra, &budget("9", "5", "64", "5", "0.5")].concat();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .env("FD_CUDA_MC_WARPS_PER_BLOCK", "4")
            .args(screen_args(&input, out, &flags))
            .output()
            .unwrap();
        assert_success(&output);
    }
    let ordered_batch = batch_manifest(&ordered);
    assert!(!ordered_batch.contains("staged_opt00_workspace"));
    let staged_batch = batch_manifest(&staged);
    assert!(staged_batch.contains(r#""ordered_pair_gradients": true"#));
    assert!(staged_batch.contains(r#""staged_opt00_workspace": true"#));
    assert!(staged_batch.contains(r#""cuda_mapping": "ordered-pair-staged-opt00-warp4-per-chain""#));
    let base_rows = summary_rows(&ordered);
    let staged_rows = summary_rows(&staged);
    assert_eq!((base_rows.len(), staged_rows.len()), (3, 3));
    for (a, b) in base_rows.iter().zip(&staged_rows) {
        let id = &a["task_id"];
        assert_eq!(id, &b["task_id"]);
        assert!(task_manifest(&staged, id).contains("ordered-pair-staged-opt00-warp4-per-chain"));
        assert_resident_screen_task_parity(&ordered, &staged, a, b, "staged opt00");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn live_gpu_screen_opt01_trial_records_and_applies_policy() {
    let dir = Scratch::new("screen-opt01-trial");
    let input = write_manifest(&dir.0, &[task("a", "1hsg", r#", "seed": 42"#)]);
    let mut poses = Vec::new();
    for (trial, mapping) in [
        ("3", "opt01-m3-warp4"),
        ("normalized-3", "opt01-m3-normalized-warp4"),
        ("rechart-3", "opt01-m3-rechart-warp4"),
        ("rechart-normalized-3", "opt01-m3-normalized-rechart-warp4"),
    ] {
        let out = dir.0.join(trial);
        screen_ok(
            &input,
            &out,
            &[
                &[
                    "--backend",
                    "cuda",
                    "--resident-mc",
                    "--optimizer",
                    "opt01",
                    "--opt01-trial",
                    trial,
                ],
                &budget("9", "5", "64", "5", "0.5"),
            ],
        );
        let batch = batch_manifest(&out);
        assert!(batch.contains(mapping) && batch.contains(r#""opt01_history": 3"#));
        assert!(batch.contains(&format!(
            "\"opt01_rechart\": {}",
            trial.starts_with("rechart-")
        )));
        assert!(task_manifest(&out, "a").contains(mapping));
        poses.push(fs::read(out.join("tasks/a/poses.pdbqt")).unwrap());
    }
    assert_ne!(poses[0], poses[1]);
}

#[test]
fn cpu_screen_records_search_strategy_and_symmetry_rmsd() {
    let dir = Scratch::new("ferrumdock-screen-cpu-lga-sym");
    let manifest = write_manifest(&dir.0, &seeded_tasks(&["a", "b"]));
    let out_dir = dir.0.join("out");
    let out = screen_fast_ok(
        &manifest,
        &out_dir,
        &["--search-strategy", "lga", "--rmsd-metric", "symmetry"],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("search_strategy = lga@1"));
    assert!(stdout.contains("rmsd_metric = symmetry"));
    for text in [batch_manifest(&out_dir), task_manifest(&out_dir, "a")] {
        assert!(text.contains("\"search_strategy\": \"lga@1\""));
        assert!(text.contains("\"rmsd_metric\": \"symmetry\""));
    }
}

#[test]
fn screen_refine_direct_applies_and_validates_flags() {
    let dir = Scratch::new("ferrumdock-screen-refine");
    let manifest = write_manifest(&dir.0, &[task("a", "1stp", r#", "seed": 5"#)]);
    let out = dir.0.join("out");
    screen_fast_ok(
        &manifest,
        &out,
        &["--refine-direct", "rescore", "--refine-top-k", "2"],
    );
    let task_manifest = task_manifest(&out, "a");
    assert!(task_manifest.contains("\"refine_direct\": \"rescore\""));
    assert!(task_manifest.contains("\"refine_top_k\": 2"));
    // WS17: additive geometry summary beside the per-pose records.
    assert!(task_manifest.contains("\"pose_geometry\": {"));
    assert!(task_manifest.contains("\"poses_valid\":"));
    // Refinement accounting is separate from search and write time.
    let batch = batch_manifest(&out);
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

    let plain = dir.0.join("plain");
    screen_fast_ok(&manifest, &plain, &[]);
    let plain_scores = fs::read_to_string(plain.join("tasks/a/scores.tsv")).unwrap();
    let plain_batch = batch_manifest(&plain);
    assert!(plain_batch.contains("\"refine_direct_ms\": 0.000"));
    assert!(plain_batch.contains("\"direct_refine_evaluations\": 0"));
    assert!(!plain_scores.contains("direct_reported_score"));

    let bad = dir.0.join("bad");
    assert_exit(&screen(&manifest, &bad, &["--refine-top-k", "2"]), 2);
    assert_exit(
        &screen(&manifest, &bad, &["--refine-direct", "everything"]),
        2,
    );
    assert!(!bad.exists());
}

fn ragged_short_task(id: &str, seed: u64) -> String {
    task(
        id,
        "3ptb",
        &format!(r#", "seed": {seed}, "mc_steps": 2, "local_evals": 32"#),
    )
}

fn ragged_long_task(id: &str) -> String {
    task_1stp_in_3ptb(
        id,
        r#", "seed": 42, "exhaustiveness": 5, "mc_steps": 5, "local_evals": 64"#,
    )
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_ragged_mc_matches_solo_thread_bfgs() {
    let dir = Scratch::new("ferrumdock-screen-gpu-ragged-mc");
    let manifest = write_manifest(
        &dir.0,
        &[
            ragged_short_task("short", 41),
            // Different geometry and different chain/local/proposal budgets, same receptor frame.
            ragged_long_task("long"),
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
        let (_, _, mixed) = assert_packed_matches_seq(
            &manifest,
            &dir.0.join(label),
            &common,
            &["--max-inflight", "2", "--ragged-mc"],
            2,
            &TASK_ARTIFACTS,
        );
        assert_eq!(stdout_count(&mixed, "grid_cache_misses"), 1);
        assert!(stdout_count(&mixed, "packed_launches") >= 2);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_resident_ragged_matches_solo_and_homogeneous_with_tail() {
    let dir = Scratch::new("ferrumdock-screen-gpu-resident-ragged-tail");
    let ids = ["short", "short-alias", "long"];
    let seeds = [41, 43, 42];
    let tasks = [
        ragged_short_task(ids[0], 41),
        ragged_short_task(ids[1], 43),
        ragged_long_task(ids[2]),
    ];
    let baseline = dir.0.join("solo");
    for (label, order, width, ragged) in [
        ("solo", [0, 1, 2], "1", false),
        ("homogeneous", [0, 1, 2], "2", false),
        ("ragged", [0, 2, 1], "2", true),
    ] {
        let manifest = write_manifest(&dir.0, &order.map(|i| tasks[i].clone()));
        let out_dir = dir.0.join(label);
        let ragged_flag: &[&str] = if ragged { &["--ragged-mc"] } else { &[] };
        let output = screen_ok(
            &manifest,
            &out_dir,
            &[
                &["--backend", "cuda"],
                &RESIDENT_WARP,
                &["--max-inflight", width],
                ragged_flag,
            ],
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

        let batch = batch_manifest(&out_dir);
        let max_tasks = check_batch_stats(&batch, if ragged { packed } else { 0 });
        assert_eq!(max_tasks, width.parse::<usize>().unwrap());
        let receipts = receipt_lines(&batch);
        let rows = summary_rows(&out_dir);
        let baseline_rows = (label != "solo").then(|| summary_rows(&baseline));
        assert_eq!(rows.len(), ids.len(), "{label}");
        assert_eq!(receipts.len(), ids.len(), "{label}");
        for (position, i) in order.into_iter().enumerate() {
            let id = ids[i];
            let row = &rows[position];
            assert_eq!(row["task_id"], id, "{label}");
            assert_eq!(row["status"], "completed", "{label}/{id}");
            assert_receipt_completed(receipts[position], id, seeds[i], &[]);
            let mapping = if ragged {
                "ragged-warp-per-chain"
            } else {
                "warp-per-chain"
            };
            assert!(
                task_manifest(&out_dir, id).contains(&format!(r#""kernel_mapping": "{mapping}""#)),
                "{label}/{id}"
            );
            let Some(baseline_rows) = &baseline_rows else {
                continue;
            };
            assert_resident_screen_task_parity(&baseline, &out_dir, &baseline_rows[i], row, label);
        }
    }
}

fn assert_resident_screen_task_parity(
    solo_dir: &Path,
    batched_dir: &Path,
    solo_row: &SummaryRow,
    row: &SummaryRow,
    label: &str,
) {
    let id = &row["task_id"];
    assert_row_fields_eq(
        row,
        solo_row,
        &[
            "status",
            "failure_kind",
            "best_reported_score",
            "total_evaluations",
            "modes_written",
        ],
        &format!("{label}/{id}"),
    );
    fn effort(manifest: &str) -> &str {
        manifest
            .split_once(r#""effort": {"#)
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0
    }
    assert_eq!(
        effort(&task_manifest(batched_dir, id)),
        effort(&task_manifest(solo_dir, id)),
        "{label}/{id}"
    );
    assert_task_files_eq(batched_dir, solo_dir, id, &TASK_ARTIFACTS);
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_resident_ragged_widths_preserve_terminal_ledger() {
    check_resident_ragged_widths(false);
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_gpu_screen_ordered_ragged_widths_preserve_terminal_ledger() {
    check_resident_ragged_widths(true);
}

fn check_resident_ragged_widths(ordered_pairs: bool) {
    let pair_flags: &[&str] = if ordered_pairs {
        &["--ordered-pair-gradients"]
    } else {
        &[]
    };
    // Reuse two prepared ligand layouts and small search budgets. A common
    // 257-task manifest leaves work after a full window at each mixed width.
    const TASKS: usize = 257;
    let dir = Scratch::new("ferrumdock-screen-gpu-resident-ragged-widths");
    let ids: Vec<_> = (0..TASKS).map(|i| format!("task-{i:03}")).collect();
    let tasks: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            if i % 2 == 0 {
                ragged_short_task(id, 41)
            } else {
                ragged_long_task(id)
            }
        })
        .collect();
    let solo = dir.0.join("solo");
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
        let manifest = write_manifest(&dir.0, &ordered_tasks);
        let out_dir = dir.0.join(label);
        let width_arg = width.to_string();
        let ragged_flag: &[&str] = if width > 1 { &["--ragged-mc"] } else { &[] };
        // Nominal admission charges at least 1 MiB per task in addition
        // to the shared grid, so a ticket cannot hold 128 tasks here.
        let split_flag: &[&str] = if split {
            &["--device-budget-mib", "128"]
        } else {
            &[]
        };
        let output = screen_ok(
            &manifest,
            &out_dir,
            &[
                &["--backend", "cuda", "--devices", "0"],
                &RESIDENT_WARP,
                &["--max-inflight", &width_arg],
                ragged_flag,
                split_flag,
                pair_flags,
            ],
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
        let batch = batch_manifest(&out_dir);
        // Ordered singleton dispatch is a one-task homogeneous wave, not a
        // ragged launch. Unordered solo still bypasses the pooled path.
        let max_tasks = check_batch_stats(&batch, if width == 1 { 0 } else { packed_launches });
        let batch_stats = format!("batches={batches}, max_tasks={max_tasks}, packed_launches={packed_launches}, packed_tasks={packed_tasks}");
        eprintln!("{label}: {batch_stats}");
        assert!((1..=width).contains(&max_tasks), "{label}: {batch_stats}");
        assert!(
            batches >= TASKS.div_ceil(max_tasks),
            "{label}: {batch_stats}"
        );
        if width == 1 {
            let waves = if ordered_pairs { TASKS } else { 0 };
            assert_eq!(
                (batches, packed_launches, packed_tasks),
                (TASKS, waves, waves)
            );
        } else {
            assert!(
                (2..=TASKS).contains(&packed_tasks),
                "{label}: {batch_stats}"
            );
            assert!(packed_launches > 0, "{label}: {batch_stats}");
        }
        if split {
            assert!(max_tasks < 128, "{label}: {batch_stats}");
            assert!(batches > TASKS.div_ceil(width), "{label}: {batch_stats}");
        }

        let rows = summary_rows(&out_dir);
        assert_eq!(rows.len(), TASKS, "{label}");
        let receipts = receipt_lines(&batch);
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
            assert_receipt_completed(
                receipt,
                id,
                41 + i % 2,
                &[
                    &format!(r#""total_evaluations": {},"#, row["total_evaluations"]),
                    r#""device_ordinal": 0,"#,
                ],
            );
            if ordered_pairs {
                let mapping = if width > 1 {
                    "ragged-ordered-pair-warp-per-chain"
                } else {
                    "ordered-pair-warp4-per-chain"
                };
                assert!(
                    task_manifest(&out_dir, id)
                        .contains(&format!(r#""kernel_mapping": "{mapping}""#)),
                    "{label}/{id}"
                );
                assert!(batch.contains(mapping));
            }
            if width > 1 {
                assert_resident_screen_task_parity(&solo, &out_dir, &baseline_rows[i], row, label);
            }
        }
        if width == 1 {
            baseline_rows = rows;
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_auto_mixed_screen_preserves_solo_identity_and_outputs() {
    let dir = Scratch::new("ferrumdock-screen-gpu-auto-mixed");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    // Small fixtures select the solo thread kernel at these per-task chain
    // counts. Only scientific input and ordinary screen capacity differ.
    let sms = fd_cuda::probe_cuda_devices().unwrap()[0].multiprocessor_count;
    let chains = if sms >= 32 { sms + 1 } else { 16384 };
    let manifest = write_manifest(&dir.0, &["rigid", "one_torsion"].map(|name| format!(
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
        screen_ok(
            &manifest,
            &dir.0.join(width),
            &[&opts, &["--max-inflight", width]],
        );
    }
    let solo_dir = dir.0.join("1");
    let mixed_dir = dir.0.join("2");
    for id in ["rigid", "one_torsion"] {
        let solo_task = task_manifest(&solo_dir, id);
        let mixed_task = task_manifest(&mixed_dir, id);
        assert!(mixed_task.contains(r#""kernel_mapping": "ragged-thread-per-pose""#));
        assert!(solo_task.contains(r#""kernel_mapping": "thread-per-pose""#));
        for field in ["config_sha256", "total_evaluations"] {
            assert_eq!(
                manifest_field_line(&mixed_task, field),
                manifest_field_line(&solo_task, field),
                "{id}: {field}"
            );
        }
        assert_task_files_eq(&solo_dir, &mixed_dir, id, &TASK_ARTIFACTS);
    }
}

#[test]
fn device_diversity_rejects_incompatible_search_before_cuda_discovery() {
    let dir = Scratch::new("ferrumdock-screen-population-flags");
    let manifest = write_manifest(&dir.0, &[task("one", "3ptb", "")]);
    for args in [
        &["--device-diversity", "--search-strategy", "csa"][..],
        &[
            "--device-diversity",
            "--backend",
            "cuda",
            "--search-strategy",
            "mc",
        ],
        &[
            "--device-diversity",
            "--backend",
            "cuda",
            "--search-strategy",
            "lga",
            "--rmsd-metric",
            "symmetry",
        ],
    ] {
        rejected_options(
            &manifest,
            &dir.0.join("unwritten"),
            args,
            "--device-diversity requires",
        );
    }
}

#[test]
#[ignore = "requires one visible NVIDIA device"]
fn live_population_diversity_matches_host_for_both_strategies() {
    let dir = Scratch::new("ferrumdock-screen-population-parity");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("seed-42", "3ptb", r#", "seed":42"#),
            task("seed-43", "3ptb", r#", "seed":43"#),
        ],
    );
    for strategy in ["csa", "lga"] {
        let base = &["--backend", "cuda", "--search-strategy", strategy][..];
        let b = budget("4", "16", "32", "3", "1.0");
        let reference = dir.0.join(format!("{strategy}-host"));
        let device = dir.0.join(format!("{strategy}-device"));
        screen_ok(&manifest, &reference, &[base, &b]);
        screen_ok(&manifest, &device, &[base, &b, &["--device-diversity"]]);
        assert_summary_parity(&device, &reference, 2, &["status"], &TASK_ARTIFACTS);
        for id in ["seed-42", "seed-43"] {
            assert!(
                task_manifest(&device, id).contains(r#""population_diversity": "cuda-direct-f64""#)
            );
        }
    }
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
        self.command(&screen_args(manifest, output, options))
    }

    #[track_caller]
    fn run_ok(&self, manifest: &str, output: &Path, options: &[&str]) -> Output {
        let out = self.run(manifest, output, options);
        assert_success(&out);
        out
    }

    #[track_caller]
    fn run_exit(&self, manifest: &str, output: &Path, options: &[&str], code: i32) -> Output {
        let out = self.run(manifest, output, options);
        assert_exit(&out, code);
        out
    }

    #[track_caller]
    fn run_reject(
        &self,
        manifest: &str,
        output: &Path,
        options: &[&str],
        code: i32,
        needle: &str,
    ) -> Output {
        let out = self.run(manifest, output, options);
        assert_exit_stderr(&out, code, needle);
        out
    }

    #[track_caller]
    fn run_verified(&self, manifest: &str, output: &Path, options: &[&str], code: i32) {
        let out = self.run_exit(manifest, output, options, code);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("Verified finalized"),
            "missing 'Verified finalized' in:\n{stdout}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn resumable_screen_verifies_request_and_keeps_terminal_failures_immutable() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-resume-request");
    let out = dir.0.join("out");
    let tasks = [
        task("done", "3ptb", r#", "seed": 17"#),
        task("bad", "unknown-resume-fixture", ""),
    ];
    let manifest = write_manifest(&dir.0, &tasks);
    let args = [&FAST[..], &["--resume", "--cpu-threads", "1"]].concat();
    ferrumdock.run_exit(&manifest, &out, &args, 1);
    assert!(out.join("batch_manifest.json").exists());
    let initial = fs::read(out.join("journal.jsonl")).unwrap();
    let summary = fs::read(out.join("batch_summary.tsv")).unwrap();
    let artifact = fs::read(out.join("tasks/done/poses.pdbqt")).unwrap();
    assert_eq!(summary_rows(&out)[1]["failure_kind"], "preparation");

    // Formatting the input JSON differently leaves the effective request intact.
    fs::write(&manifest, format!("[ {} ]\n", tasks.join(", "))).unwrap();
    ferrumdock.run_verified(&manifest, &out, &args, 1);
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), initial);
    assert_eq!(fs::read(out.join("batch_summary.tsv")).unwrap(), summary);

    ferrumdock.run_reject(
        &manifest,
        &out,
        &[&args[..], &["--seed", "33"]].concat(),
        1,
        "request or shard digest mismatch",
    );
    ferrumdock.run_reject(
        &manifest,
        &out,
        &["--overwrite"],
        2,
        "cannot be overwritten",
    );
    assert_eq!(
        fs::read(out.join("tasks/done/poses.pdbqt")).unwrap(),
        artifact
    );
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), initial);
}

#[cfg(target_os = "linux")]
#[test]
fn empirical_pool_database_preserves_candidates_across_storage_and_resume() {
    let fd = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-pool-db");
    let manifest = write_manifest(&dir.0, &[task("case", "10gs", "")]);
    let base = [
        &FAST[..],
        &[
            "--cpu-threads",
            "1",
            "--pose-ranking",
            "empirical-core-v1",
            "--pose-ranking-pool",
            "12",
            "--dump-empirical-pool",
        ],
    ]
    .concat();
    let loose = dir.0.join("files");
    fd.run_ok(&manifest, &loose, &base);
    let original = fs::read(loose.join("tasks/case/empirical_pool.json")).unwrap();
    assert!(!original.is_empty());
    for resume in [false, true] {
        let root = dir.0.join(format!("db-{resume}"));
        let dest = dir.0.join(format!("export-{resume}"));
        let mut args = base.clone();
        args.extend(["--result-db", "--store-modes", "1"]);
        if resume {
            args.push("--resume");
        }
        fd.run_ok(&manifest, &root, &args);
        if resume {
            fd.run_verified(&manifest, &root, &args, 0);
        }
        assert!(!root.join("tasks").exists());
        assert!(batch_manifest(&root).contains("text-empirical-pool-v1"));
        assert_success(&fd.command(&[
            "export",
            root.to_str().unwrap(),
            "--task-id",
            "case",
            "--out",
            dest.to_str().unwrap(),
        ]));
        assert_eq!(
            fs::read(dest.join("empirical_pool.json")).unwrap(),
            original
        );
    }
    let args = [&base[..], &["--result-db", "--pose-store", "dof"]].concat();
    fd.run_reject(
        &manifest,
        &dir.0.join("dof"),
        &args,
        2,
        "--dump-empirical-pool",
    );
}

#[cfg(target_os = "linux")]
#[test]
fn database_pool_no_pose_keeps_diagnostics_without_fabricating_candidates() {
    let fd = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-pool-no-pose");
    let manifest = mixed_manifest(&dir.0);
    let out = dir.0.join("db");
    let args = [
        &FAST[..],
        &[
            "--cpu-threads",
            "1",
            "--pose-ranking",
            "empirical-core-v1",
            "--dump-empirical-pool",
            "--result-db",
            "--resume",
        ],
    ]
    .concat();
    fd.run_exit(&manifest, &out, &args, 1);
    fd.run_verified(&manifest, &out, &args, 1);
    assert_eq!(summary_rows(&out)[1]["failure_kind"], "no_valid_pose");
    let dest = dir.0.join("diagnostics");
    assert_success(&fd.command(&[
        "export",
        out.to_str().unwrap(),
        "--task-id",
        "tiny",
        "--out",
        dest.to_str().unwrap(),
    ]));
    assert!(dest.join("manifest.json").is_file());
    assert!(dest.join("scores.tsv").is_file());
    assert!(!dest.join("empirical_pool.json").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn resumable_screen_seals_empirical_pool() {
    let fd = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-resume-pool");
    let manifest = write_manifest(&dir.0, &[task("case", "10gs", "")]);
    let out = dir.0.join("out");
    let args = [
        &FAST[..],
        &[
            "--resume",
            "--cpu-threads",
            "1",
            "--pose-ranking",
            "empirical-core-v1",
            "--dump-empirical-pool",
        ],
    ]
    .concat();
    fd.run_ok(&manifest, &out, &args);
    fd.run_ok(&manifest, &out, &args);
    let path = out.join("tasks/case/empirical_pool.json");
    let original = fs::read(&path).unwrap();
    fs::write(&path, b"{}").unwrap();
    fd.run_reject(&manifest, &out, &args, 1, "empirical_pool.json");
    fs::remove_file(&path).unwrap();
    fd.run_reject(&manifest, &out, &args, 1, "empirical_pool.json");
    fs::write(&path, original).unwrap();
    fd.run_ok(&manifest, &out, &args);
}

#[cfg(target_os = "linux")]
#[test]
fn resumable_screen_rejects_tampered_terminal_artifacts() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-resume-tamper");
    let manifest = mixed_manifest(&dir.0);
    let out = dir.0.join("out");
    let args = [&FAST[..], &["--resume", "--cpu-threads", "1"]].concat();
    ferrumdock.run_exit(&manifest, &out, &args, 1);
    let rows = summary_rows(&out);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[1]["failure_kind"], "no_valid_pose");
    assert_eq!(rows[2]["failure_kind"], "preparation");

    let published = [
        "journal.jsonl",
        "batch_summary.tsv",
        "batch_manifest.json",
        "tasks/good-1/poses.pdbqt",
        "tasks/good-2/poses.pdbqt",
    ]
    .map(|name| (out.join(name), fs::read(out.join(name)).unwrap()));
    let assert_unchanged = || {
        for (path, bytes) in &published {
            assert_eq!(&fs::read(path).unwrap(), bytes, "{path:?}");
        }
    };
    let reject = |diagnostic: &str| {
        let run = ferrumdock.run_reject(&manifest, &out, &args, 1, diagnostic);
        assert!(!String::from_utf8_lossy(&run.stdout).contains("Verified finalized"));
        assert_unchanged();
    };

    // Search failures have sealed diagnostic artifacts even though they have no poses.
    let diagnostic = out.join("tasks/tiny/manifest.json");
    let original = fs::read(&diagnostic).unwrap();
    let mut changed = original.clone();
    changed.push(b'\n');
    fs::write(&diagnostic, &changed).unwrap();
    reject("artifact SHA-256 mismatch");
    assert_eq!(fs::read(&diagnostic).unwrap(), changed);
    fs::remove_file(&diagnostic).unwrap();
    reject("tasks/tiny/manifest.json");
    assert!(!diagnostic.exists());
    fs::write(&diagnostic, &original).unwrap();

    // Preparation failures seal an empty artifact set. A stale result must
    // neither be adopted nor removed when a finalized run is verified.
    let unexpected = out.join("tasks/missing");
    fs::create_dir(&unexpected).unwrap();
    let stale = unexpected.join("poses.pdbqt");
    fs::write(&stale, b"stale result").unwrap();
    reject("unexpected artifact directory for terminal failure");
    assert_eq!(fs::read(&stale).unwrap(), b"stale result");
    fs::remove_file(stale).unwrap();
    fs::remove_dir(unexpected).unwrap();

    // Restoring the exact committed state makes the run verifiable again.
    ferrumdock.run_verified(&manifest, &out, &args, 1);
    assert_eq!(summary_rows(&out), rows);
    assert_unchanged();
}

#[cfg(target_os = "linux")]
#[test]
fn verified_slurm_shards_reconcile_in_original_order_with_single_screen_results() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-journal-shards");
    let single = dir.0.join("single");
    let left = dir.0.join("left");
    let right = dir.0.join("right");
    let out = dir.0.join("reconciled");
    let manifest = write_manifest(
        &dir.0,
        &[
            task("zeta", "3ptb", r#", "seed": 17"#),
            task("alpha", "3ptb", r#", "seed": 19"#),
            task("mu", "3ptb", r#", "seed": 23"#),
        ],
    );
    let shared = [&FAST[..], &["--cpu-threads", "1"]].concat();
    ferrumdock.run_ok(&manifest, &single, &[&shared[..], &["--resume"]].concat());
    for (path, index) in [(&left, "0"), (&right, "1")] {
        ferrumdock.run_ok(
            &manifest,
            path,
            &[&shared[..], &["--shard-index", index, "--shard-count", "2"]].concat(),
        );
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
    assert_success(&merge(&sources, &out));
    let ledger = fs::read_to_string(out.join("task_ledger.jsonl")).unwrap();
    let rows: Vec<_> = ledger.lines().skip(1).collect();
    assert_eq!(rows.len(), 3);
    let single_rows = summary_rows(&single);
    for (index, (row, expected)) in rows.iter().zip(single_rows).enumerate() {
        let id = &expected["task_id"];
        assert_has(
            row,
            &[
                &format!(r#""ordinal":{index},"task_id":"{id}","attempt":1"#),
                r#""status":"completed""#,
                &format!(r#""total_evaluations":{}"#, expected["total_evaluations"]),
            ],
        );
        let shard = if index % 2 == 0 { &left } else { &right };
        for leaf in ["poses.pdbqt", "scores.tsv"] {
            let relative = Path::new("tasks").join(id).join(leaf);
            let bytes = fs::read(single.join(&relative)).unwrap();
            assert_eq!(bytes, fs::read(shard.join(relative)).unwrap());
            assert!(row.contains(&fd_chem::sha256_hex(&bytes)), "{row}");
        }
    }
    for invalid in [
        left.display().to_string(),
        format!("{0},{0}", left.display()),
    ] {
        let target = dir.0.join("incomplete");
        assert_exit(&merge(&invalid, &target), 1);
        assert!(!target.exists());
    }
    let nested = left.join("nested").join("duplicate-results");
    assert_exit(&merge(&sources, &nested), 1);
    assert!(!left.join("nested").exists());
    fs::write(right.join("tasks/alpha/poses.pdbqt"), b"corrupt").unwrap();
    let target = dir.0.join("corrupt");
    assert_exit_stderr(&merge(&sources, &target), 1, "SHA-256 mismatch");
    assert!(!target.exists());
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

fn canonical_counts(batches: &[RecordBatch], column: &str) -> Vec<Option<u64>> {
    batches
        .iter()
        .flat_map(|batch| canonical::column::<UInt64Array>(batch, column).iter())
        .collect()
}

fn canonical_coordinates(batches: &[RecordBatch]) -> Vec<Vec<f64>> {
    batches
        .iter()
        .flat_map(|batch| {
            let list = canonical::column::<ListArray>(batch, "coordinates_xyz");
            (0..list.len()).map(move |i| list.value(i))
        })
        .map(|values| {
            let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
            values.values().to_vec()
        })
        .collect()
}

/// `CANONICAL_FAST` minus any default the caller overrides in `extra`.
fn canonical_fast(extra: &[&str]) -> Vec<&'static str> {
    let mut fast = CANONICAL_FAST.to_vec();
    if extra.contains(&"--num-modes") {
        let at = fast.iter().position(|a| *a == "--num-modes").unwrap();
        fast.drain(at..at + 2);
    }
    fast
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
    args.extend(canonical_fast(extra));
    // The strict hard-reference finalizer is the only qualified v1 path.
    if !extra.contains(&"--refine-direct") {
        args.extend(["--refine-direct", "rescore"]);
    }
    args.extend_from_slice(extra);
    (screen(manifest, &out_dir, &args), dataset)
}

#[track_caller]
fn assert_canonical_rejected(
    manifest: &str,
    dir: &Path,
    name: &str,
    extra: &[&str],
    needle: Option<&str>,
) {
    let (run, dataset) = canonical_screen(manifest, dir, name, extra);
    match needle {
        Some(n) => assert_exit_stderr(&run, 2, n),
        None => assert_exit(&run, 2),
    }
    assert!(!dataset.exists() && !dir.join(format!("{name}-out")).exists());
}

#[track_caller]
fn assert_mixed_canonical_tasks(dataset: &Path) -> Vec<RecordBatch> {
    assert_eq!(validated_poses(dataset), 4);
    let tasks = canonical::batches(dataset, "tasks");
    assert_eq!(
        canonical_ids(&tasks, "task_id"),
        ["good-1", "tiny", "missing", "good-2"]
    );
    assert_eq!(
        canonical_ids(&tasks, "status"),
        ["completed", "no_valid_pose", "rejected", "completed"]
    );
    tasks
}

#[test]
fn canonical_screen_publishes_one_terminal_row_per_task_in_manifest_order() {
    let dir = Scratch::new("ferrumdock-screen-canonical-mixed");
    let manifest = mixed_manifest(&dir.0);
    let (first, a) = canonical_screen(&manifest, &dir.0, "a", &[]);
    // Exit 1 reports the failed tasks; the dataset itself is complete.
    assert_exit_stderr(&first, 1, "2 of 4 tasks did not complete");
    let (second, b) = canonical_screen(&manifest, &dir.0, "b", &[]);
    assert_exit(&second, 1);
    assert!(fs::read_to_string(a.join("manifest.json"))
        .unwrap()
        .contains("\"schema\":\"fd-result-v1\""));

    let tables = |dataset: &Path| {
        ["tasks", "molecules", "conformers", "poses"]
            .map(|table| canonical::batches(dataset, table))
    };
    let [tasks, molecules, conformers, poses] = tables(&a);
    assert_mixed_canonical_tasks(&a);
    assert_eq!(
        canonical_counts(&tasks, "logical_ordinal"),
        [Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(
        canonical_counts(&tasks, "retained_count"),
        [Some(2), Some(0), Some(0), Some(2)]
    );
    // Known effort stays known; a preparation rejection never ran anything.
    let work = canonical_counts(&tasks, "work_evaluations");
    assert!(work[0].unwrap() > 0 && work[1].unwrap() > 0);
    assert_eq!(work[2], Some(0));
    // No observed execution is invented for the unresolved input.
    let execution = canonical::strings(&tasks, "execution_identity_id");
    assert!(execution[0].is_some() && execution[1].is_some() && execution[3].is_some());
    assert!(execution[2].is_none());
    let codes = canonical::strings(&tasks, "error_code");
    assert_eq!(codes[2].as_deref(), Some("preparation_failed"));
    assert!(codes[0].is_none() && codes[3].is_none());
    let operations = canonical_ids(&tasks, "operation");
    assert!(operations.iter().all(|o| o == "screen"));

    // Duplicate inputs publish one molecule and one conformer per prepared
    // receptor and ligand, shared by both completed tasks.
    assert_eq!(canonical_ids(&molecules, "molecule_id").len(), 2);
    assert_eq!(canonical_ids(&conformers, "conformer_id").len(), 2);
    assert_eq!(canonical_ids(&molecules, "role"), ["receptor", "ligand"]);
    // Ranks are per task and the seed enters the request identity.
    assert_eq!(
        canonical_counts(&poses, "rank"),
        [Some(1), Some(2), Some(1), Some(2)]
    );
    let task_of_pose = canonical_ids(&poses, "task_id");
    assert_eq!(task_of_pose, ["good-1", "good-1", "good-2", "good-2"]);
    let digests = canonical_ids(&tasks, "request_digest");
    assert_eq!(
        digests
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4
    );

    // Exact post-finalization coordinates: the rank-1 pose equals the legacy
    // pose file of the same task to its printed precision.
    let coordinates = canonical_coordinates(&poses);
    let legacy = fs::read_to_string(dir.0.join("a-out/tasks/good-1/poses.pdbqt")).unwrap();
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
    let [b_tasks, b_molecules, b_conformers, b_poses] = tables(&b);
    for (table, ours, theirs, column) in [
        ("tasks", &tasks, &b_tasks, "task_id"),
        ("tasks", &tasks, &b_tasks, "request_digest"),
        ("tasks", &tasks, &b_tasks, "execution_identity_id"),
        ("molecules", &molecules, &b_molecules, "molecule_id"),
        ("conformers", &conformers, &b_conformers, "conformer_id"),
    ] {
        assert_eq!(
            canonical::strings(ours, column),
            canonical::strings(theirs, column),
            "{table}.{column}"
        );
    }
    assert_eq!(coordinates, canonical_coordinates(&b_poses));
}

#[test]
fn canonical_screen_unresolved_request_digest_is_a_separate_deterministic_domain() {
    let dir = Scratch::new("ferrumdock-screen-canonical-unresolved");
    let manifest = write_manifest(
        &dir.0,
        &[
            entry_3ptb("gone-a", "absent-a.fdmol"),
            entry_3ptb("gone-b", "absent-b.fdmol"),
            task("ok", "3ptb", ""),
        ],
    );
    let (run, a) = canonical_screen(&manifest, &dir.0, "a", &[]);
    assert_eq!(run.status.code(), Some(1));
    let (_, b) = canonical_screen(&manifest, &dir.0, "b", &[]);
    let digests =
        |dataset: &Path| canonical_ids(&canonical::batches(dataset, "tasks"), "request_digest");
    let first = digests(&a);
    assert_eq!(first, digests(&b));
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
}

#[test]
fn canonical_screen_all_failed_batch_still_publishes_terminal_rows() {
    let dir = Scratch::new("ferrumdock-screen-canonical-all-failed");
    let manifest = write_manifest(&dir.0, &[entry_3ptb("only", "absent.fdmol")]);
    let (run, dataset) = canonical_screen(&manifest, &dir.0, "ds", &[]);
    assert_eq!(run.status.code(), Some(1));
    assert_eq!(validated_poses(&dataset), 0);
    let status = canonical_ids(&canonical::batches(&dataset, "tasks"), "status");
    assert_eq!(status, ["rejected"]);
    assert!(canonical_ids(&canonical::batches(&dataset, "molecules"), "molecule_id").is_empty());
}

#[test]
fn screen_preview_stays_the_default_and_explicit_preview_matches() {
    let dir = Scratch::new("ferrumdock-screen-canonical-preview");
    let manifest = write_manifest(&dir.0, &[task("p", "3ptb", "")]);
    for (name, schema) in [("default", None), ("explicit", Some("preview"))] {
        let dataset = dir.0.join(name);
        let out_dir = dir.0.join(format!("{name}-out"));
        let mut extra = vec!["--parquet-dir", dataset.to_str().unwrap(), "--seed", "3"];
        if let Some(schema) = schema {
            extra.extend(["--result-schema", schema]);
        }
        extra.extend(CANONICAL_FAST);
        let run = screen(&manifest, &out_dir, &extra);
        assert_success(&run);
        let text = fs::read_to_string(dataset.join("manifest.json")).unwrap();
        assert!(text.contains("fd-screen-parquet-preview-1"), "{text}");
    }
}

#[test]
fn canonical_screen_rejects_unsupported_requests_before_any_work() {
    let dir = Scratch::new("ferrumdock-screen-canonical-reject");
    let manifest = write_manifest(&dir.0, &[task("r", "3ptb", "")]);
    let v1 = |extra: &[&'static str]| {
        [&["--parquet-dir", "P", "--result-schema", "v1"][..], extra].concat()
    };
    let rescore =
        |extra: &[&'static str]| v1(&[&["--refine-direct", "rescore"][..], extra].concat());
    let cases: [(&str, Vec<&str>); 10] = [
        ("needs-parquet", vec!["--result-schema", "v1"]),
        (
            "unknown-schema",
            vec!["--parquet-dir", "P", "--result-schema", "v2"],
        ),
        // Without the strict finalizer neither default nor none is qualified.
        ("default-none", v1(&[])),
        ("explicit-none", v1(&["--refine-direct", "none"])),
        ("minimize", v1(&["--refine-direct", "minimize"])),
        ("top-k", rescore(&["--refine-top-k", "1"])),
        ("gpu", rescore(&["--backend", "cuda"])),
        ("preview-resume", vec!["--parquet-dir", "P", "--resume"]),
        (
            "shards",
            rescore(&["--shard-index", "0", "--shard-count", "2"]),
        ),
        ("non-mc", rescore(&["--search-strategy", "lga"])),
    ];
    for (label, flags) in cases {
        let dataset = dir.0.join(format!("{label}-ds"));
        let out_dir = dir.0.join(format!("{label}-out"));
        let ds = dataset.to_str().unwrap();
        let flags: Vec<&str> = flags
            .iter()
            .map(|&f| if f == "P" { ds } else { f })
            .collect();
        assert_exit(&screen(&manifest, &out_dir, &flags), 2);
        assert!(!dataset.exists() && !out_dir.exists(), "{label} did work");
    }
}

#[test]
fn canonical_screen_enforces_the_task_and_pose_caps_before_work() {
    let dir = Scratch::new("ferrumdock-screen-canonical-caps");
    let many: Vec<String> = (0..1025)
        .map(|i| task(&format!("t{i}"), "3ptb", ""))
        .collect();
    let manifest = write_manifest(&dir.0, &many);
    assert_canonical_rejected(&manifest, &dir.0, "tasks", &[], None);

    let one = write_manifest(&dir.0, &[task("one", "3ptb", "")]);
    assert_canonical_rejected(
        &one,
        &dir.0,
        "poses",
        &["--num-modes", "20000"],
        Some("capacity exceeded"),
    );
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
    let dir = Scratch::new("ferrumdock-screen-canonical-checksum-free");
    let lig_a = write_checksum_free_screen_ligand(&dir.0.join("lig-a"), 0.0, 0);
    let lig_b = write_checksum_free_screen_ligand(&dir.0.join("lig-b"), 0.75, 0);
    assert_eq!(fs::read(&lig_a).unwrap(), fs::read(&lig_b).unwrap());

    let entry = |id: &str, lig: &Path| {
        box_file_entry(
            id,
            &complex_file("3ptb", "receptor.fdmol"),
            &lig.display().to_string(),
            &complex_file("3ptb", "box.json"),
        )
    };
    let manifest = write_manifest(&dir.0, &[entry("cf-a", &lig_a), entry("cf-b", &lig_b)]);
    let (run, dataset) = canonical_screen(&manifest, &dir.0, "pair", &[]);
    assert_success(&run);
    assert_eq!(validated_poses(&dataset), 4);
    let table = |name| canonical::batches(&dataset, name);
    assert_eq!(
        canonical_ids(&table("molecules"), "role"),
        ["receptor", "ligand"]
    );
    let conformers = table("conformers");
    let conformer_ids = canonical_ids(&conformers, "conformer_id");
    assert_eq!(conformer_ids.len(), 3);
    let conformer_coords = canonical_coordinates(&conformers);
    assert_ne!(conformer_coords[1], conformer_coords[2]);
    for (a_xyz, b_xyz) in conformer_coords[1]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(conformer_coords[2].as_chunks::<3>().0)
    {
        assert!((b_xyz[0] - a_xyz[0] - 0.75).abs() < 1e-6);
        assert!((b_xyz[1] - a_xyz[1]).abs() < 1e-6);
        assert!((b_xyz[2] - a_xyz[2]).abs() < 1e-6);
    }
    let pose_conformers = canonical_ids(&table("poses"), "ligand_conformer_id");
    assert_eq!(
        pose_conformers,
        [
            conformer_ids[1].clone(),
            conformer_ids[1].clone(),
            conformer_ids[2].clone(),
            conformer_ids[2].clone(),
        ]
    );
    let request_digests = canonical_ids(&table("tasks"), "request_digest");
    assert_eq!(request_digests.len(), 2);
    assert_ne!(
        request_digests[0], request_digests[1],
        "distinct checksum-free starting conformers must produce distinct request digests"
    );

    // Explicit over-limit (> 16 MiB) input byte count across a checksum-free
    // same-manifest pair: each task alone is 9 MiB (< 16 MiB), combined > 16 MiB.
    let big_a = write_checksum_free_screen_ligand(&dir.0.join("big-a"), 0.0, 9 * 1024 * 1024);
    let big_b = write_checksum_free_screen_ligand(&dir.0.join("big-b"), 0.75, 9 * 1024 * 1024);
    assert_eq!(fs::read(&big_a).unwrap(), fs::read(&big_b).unwrap());
    let over_manifest = write_manifest(&dir.0, &[entry("big-1", &big_a), entry("big-2", &big_b)]);
    assert_canonical_rejected(
        &over_manifest,
        &dir.0,
        "over-bytes",
        &[],
        Some("capacity exceeded"),
    );
}

#[test]
fn canonical_screen_failed_task_request_binds_box_values_never_paths() {
    let dir = Scratch::new("ferrumdock-screen-canonical-box");
    let explicit = |id: &str, size: f64| {
        entry(
            id,
            &complex_file("3ptb", "absent-receptor.fdmol"),
            &complex_file("3ptb", "ligand.fdmol"),
            &format!(r#""box": {{"center": [0, 0, 0], "size": [{size}, 10, 10]}}"#),
        )
    };
    let boxed = |id: &str, folder: &str, size: f64| {
        let path = dir.0.join(folder);
        fs::create_dir_all(&path).unwrap();
        fs::write(
            path.join("box.json"),
            format!(r#"{{"center": [0, 0, 0], "size": [{size}, 10, 10]}}"#),
        )
        .unwrap();
        box_file_entry(
            id,
            &complex_file("3ptb", "absent-receptor.fdmol"),
            &complex_file("3ptb", "ligand.fdmol"),
            &path.join("box.json").display().to_string(),
        )
    };
    // Same task label so only the box can tell the requests apart.
    let digests = |name: &str, entry: String| {
        let manifest = write_manifest(&dir.0, &[entry]);
        let (run, dataset) = canonical_screen(&manifest, &dir.0, name, &[]);
        assert_eq!(run.status.code(), Some(1));
        let tasks = canonical::batches(&dataset, "tasks");
        let digest = canonical_ids(&tasks, "request_digest")[0].clone();
        let raw = fs::read(dataset.join("chunks/000000/tasks.parquet")).unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        assert!(!text.contains("absent-receptor") && !text.contains(dir.0.to_str().unwrap()));
        let messages = canonical::strings(&tasks, "error_message");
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
}

// ---- `screen --resume --result-schema v1`: canonical results through the journal.

/// Cells of every canonical row without the columns derived from the run id.
fn canonical_projection(dataset: &Path) -> Vec<String> {
    let mut rows = Vec::new();
    for table in ["molecules", "conformers", "tasks", "poses"] {
        for batch in canonical::batches(dataset, table) {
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
    args.extend(canonical_fast(extra));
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
    let dir = Scratch::new("ferrumdock-screen-canonical-resume");
    let manifest = mixed_manifest(&dir.0);
    let (fresh, fresh_dataset) = canonical_screen(&manifest, &dir.0, "fresh", &[]);
    assert_exit(&fresh, 1);

    let dataset = dir.0.join("resumed");
    let out = dir.0.join("resumed-out");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    ferrumdock.run_reject(&manifest, &out, &args, 1, "2 of 4 tasks did not complete");
    let tasks = assert_mixed_canonical_tasks(&dataset);
    // Terminal rows, work and final coordinates equal the fresh route's.
    assert_eq!(
        canonical_projection(&dataset),
        canonical_projection(&fresh_dataset)
    );
    let work = canonical_counts(&tasks, "work_evaluations");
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
    let pose_ids = || canonical_ids(&canonical::batches(&dataset, "poses"), "pose_id");
    let first_pose_ids = pose_ids();

    // A finished journal verifies and neither rewrites nor republishes anything.
    let before = (
        fs::read(out.join("journal.jsonl")).unwrap(),
        fs::read(dataset.join("manifest.json")).unwrap(),
    );
    ferrumdock.run_verified(&manifest, &out, &args, 1);
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), before.0);
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), before.1);
    assert_eq!(pose_ids(), first_pose_ids);
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_adopts_only_the_exactly_committed_dataset() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-canonical-adopt");
    let manifest = mixed_manifest(&dir.0);
    let dataset = dir.0.join("ds");
    let out = dir.0.join("out");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    ferrumdock.run_exit(&manifest, &out, &args, 1);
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
    ferrumdock.run_exit(&manifest, &out, &args, 1);
    assert_eq!(fs::read(batch("batch_summary.tsv")).unwrap(), summary);
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), committed);

    // Dataset and marker both missing: rebuilt only from the sealed tasks and
    // accepted only because its digest equals the durable commitment.
    drop_batch();
    fs::rename(&dataset, dir.0.join("moved-away")).unwrap();
    ferrumdock.run_exit(&manifest, &out, &args, 1);
    assert_eq!(fs::read(dataset.join("manifest.json")).unwrap(), committed);
    assert_eq!(validated_poses(&dataset), 4);
    assert!(batch("batch_manifest.json").exists());

    // A different dataset at the destination is never adopted or replaced.
    drop_batch();
    fs::create_dir(dir.0.join("foreign-in")).unwrap();
    let foreign_manifest = write_manifest(&dir.0.join("foreign-in"), &[task("only", "3ptb", "")]);
    let (foreign, foreign_dataset) = canonical_screen(&foreign_manifest, &dir.0, "foreign", &[]);
    assert_success(&foreign);
    let foreign_bytes = fs::read(foreign_dataset.join("manifest.json")).unwrap();
    fs::rename(&dataset, dir.0.join("original")).unwrap();
    fs::rename(&foreign_dataset, &dataset).unwrap();
    ferrumdock.run_reject(&manifest, &out, &args, 1, "durable commitment");
    assert_eq!(
        fs::read(dataset.join("manifest.json")).unwrap(),
        foreign_bytes
    );
    assert!(!batch("batch_manifest.json").exists());
    fs::remove_dir_all(&dataset).unwrap();
    fs::rename(dir.0.join("original"), &dataset).unwrap();

    // A sealed artifact changed after the commit is refused, not reparsed.
    let pose_file = out.join("tasks/good-1/canonical/chunks/000000/poses.parquet");
    let genuine = fs::read(&pose_file).unwrap();
    let mut tampered = genuine.clone();
    tampered[genuine.len() / 2] ^= 1;
    fs::write(&pose_file, tampered).unwrap();
    ferrumdock.run_reject(&manifest, &out, &args, 1, "SHA-256 mismatch");
    fs::write(&pose_file, genuine).unwrap();

    // So is a directory swapped for a link.
    let sealed_dir = out.join("tasks/good-1/canonical");
    fs::rename(&sealed_dir, dir.0.join("elsewhere")).unwrap();
    std::os::unix::fs::symlink(dir.0.join("elsewhere"), &sealed_dir).unwrap();
    ferrumdock.run_reject(&manifest, &out, &args, 1, "real directory");
    assert!(!batch("batch_manifest.json").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_resume_never_adopts_an_uncommitted_dataset_and_rejects_incompatible_requests() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-canonical-compat");
    let manifest = write_manifest(&dir.0, &[task("one", "3ptb", "")]);

    // No journal and an existing destination: refused before any output.
    let occupied = dir.0.join("occupied");
    fs::create_dir(&occupied).unwrap();
    let out = dir.0.join("out");
    let args = resume_args(occupied.to_str().unwrap(), &[]);
    ferrumdock.run_exit(&manifest, &out, &args, 2);
    assert!(!out.exists());
    assert_eq!(fs::read_dir(&occupied).unwrap().count(), 0);
    fs::remove_dir(&occupied).unwrap();

    let dataset = dir.0.join("ds");
    let args = resume_args(dataset.to_str().unwrap(), &[]);
    ferrumdock.run_ok(&manifest, &out, &args);
    let journal = fs::read(out.join("journal.jsonl")).unwrap();
    // Changed policy or a legacy request cannot resume a canonical journal.
    for extra in [vec!["--num-modes", "1"], vec!["--seed", "4"]] {
        let changed = resume_args(dataset.to_str().unwrap(), &extra);
        ferrumdock.run_reject(&manifest, &out, &changed, 1, "digest mismatch");
    }
    let flat = [&["--resume", "--seed", "3"][..], &CANONICAL_FAST].concat();
    ferrumdock.run_reject(&manifest, &out, &flat, 1, "digest mismatch");
    ferrumdock.run_exit(
        &manifest,
        &out,
        &["--resume", "--parquet-dir", dataset.to_str().unwrap()],
        2,
    );
    // And a legacy flat journal rejects a canonical request.
    let legacy_out = dir.0.join("legacy-out");
    ferrumdock.run_ok(&manifest, &legacy_out, &flat);
    let header = fs::read_to_string(legacy_out.join("journal.jsonl")).unwrap();
    assert!(!header.lines().next().unwrap().contains("result_schema"));
    let other = dir.0.join("other-ds");
    let canonical = resume_args(other.to_str().unwrap(), &[]);
    ferrumdock.run_reject(&manifest, &legacy_out, &canonical, 1, "digest mismatch");
    assert!(!other.exists());
    assert_eq!(fs::read(out.join("journal.jsonl")).unwrap(), journal);
}

#[test]
fn screen_supports_wide_pool_pose_ranking_torsion_bank_result_db_and_resume_guards() {
    let ferrumdock = PinnedScreen::new();
    let dir = Scratch::new("ferrumdock-screen-pose-ranking");
    let manifest = write_manifest(&dir.0, &[task("t1", "10gs", ""), task("t2", "1stp", "")]);

    let base_args = [
        "--backend",
        "cpu",
        "--scoring",
        "vina",
        "--seed",
        "42",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "4",
        "--local-evals",
        "32",
        "--num-modes",
        "3",
        "--cpu-threads",
        "1",
    ];

    // 1. Omitted vs explicit --pose-ranking default --init-sampler random are byte-identical.
    let out_omitted = dir.0.join("omitted");
    let out_default = dir.0.join("default");
    ferrumdock.run_ok(&manifest, &out_omitted, &base_args);
    let explicit_default = [
        &base_args[..],
        &["--pose-ranking", "default", "--init-sampler", "random"],
    ]
    .concat();
    ferrumdock.run_ok(&manifest, &out_default, &explicit_default);
    for tid in ["t1", "t2"] {
        assert_eq!(
            fs::read_to_string(out_omitted.join(format!("tasks/{tid}/scores.tsv"))).unwrap(),
            fs::read_to_string(out_default.join(format!("tasks/{tid}/scores.tsv"))).unwrap(),
        );
        assert_eq!(
            fs::read_to_string(out_omitted.join(format!("tasks/{tid}/poses.pdbqt"))).unwrap(),
            fs::read_to_string(out_default.join(format!("tasks/{tid}/poses.pdbqt"))).unwrap(),
        );
    }

    // 2. Wide-pool empirical-core-v1 + torsion-bank is deterministic, truncates to --num-modes 3,
    //    and records provenance in batch_manifest.json and per-task manifest.json.
    let emp_args = [
        &base_args[..],
        &[
            "--init-sampler",
            "torsion-bank",
            "--pose-ranking",
            "empirical-core-v1",
            "--pose-ranking-pool",
            "12",
        ],
    ]
    .concat();
    let out_emp_a = dir.0.join("emp_a");
    let out_emp_b = dir.0.join("emp_b");
    ferrumdock.run_ok(&manifest, &out_emp_a, &emp_args);
    ferrumdock.run_ok(&manifest, &out_emp_b, &emp_args);
    let batch_manifest = fs::read_to_string(out_emp_a.join("batch_manifest.json")).unwrap();
    assert!(batch_manifest.contains("\"init_sampler\": \"torsion-bank\""));
    assert!(batch_manifest.contains("\"pose_ranking\": \"empirical-core-v1\""));
    assert!(batch_manifest.contains("\"pose_ranking_pool\": 12"));
    for tid in ["t1", "t2"] {
        let scores_a =
            fs::read_to_string(out_emp_a.join(format!("tasks/{tid}/scores.tsv"))).unwrap();
        let scores_b =
            fs::read_to_string(out_emp_b.join(format!("tasks/{tid}/scores.tsv"))).unwrap();
        assert_eq!(scores_a, scores_b);
        let row_count = scores_a.lines().filter(|l| !l.trim().is_empty()).count() - 1;
        assert!((1..=3).contains(&row_count), "{tid}: {row_count} rows");
        let task_manifest =
            fs::read_to_string(out_emp_a.join(format!("tasks/{tid}/manifest.json"))).unwrap();
        assert!(task_manifest.contains("\"init_sampler\": \"torsion-bank\""));
        assert!(task_manifest.contains("\"num_modes_requested\": 3"));
    }

    // 3. Empirical local refinement profile works in screen.
    let ref_args = [
        &base_args[..],
        &[
            "--pose-ranking",
            "empirical-core-v1-refine",
            "--empirical-refine-top-k",
            "3",
            "--empirical-refine-evals",
            "16",
        ],
    ]
    .concat();
    let out_ref = dir.0.join("emp_ref");
    ferrumdock.run_ok(&manifest, &out_ref, &ref_args);
    let ref_manifest = fs::read_to_string(out_ref.join("batch_manifest.json")).unwrap();
    assert!(ref_manifest.contains("\"pose_ranking\": \"empirical-core-v1-refine\""));
    assert!(ref_manifest.contains("\"empirical_refine_top_k\": 3"));
    assert!(ref_manifest.contains("\"empirical_refine_evals\": 16"));

    // 4. --result-db works cleanly with --pose-ranking empirical-core-v1 + --init-sampler torsion-bank.
    let db_args = [&emp_args[..], &["--result-db"]].concat();
    let out_db = dir.0.join("emp_db");
    ferrumdock.run_ok(&manifest, &out_db, &db_args);
    assert!(out_db.join("results.parquet").is_file());
    assert!(!out_db.join("tasks").exists());

    // 5. --resume fails closed if --pose-ranking or --init-sampler changes.
    #[cfg(target_os = "linux")]
    {
        let out_res = dir.0.join("resumable");
        let res_base = [&base_args[..], &["--resume"]].concat();
        ferrumdock.run_ok(&manifest, &out_res, &res_base);
        let res_emp = [
            &base_args[..],
            &["--resume", "--pose-ranking", "empirical-core-v1"],
        ]
        .concat();
        ferrumdock.run_reject(&manifest, &out_res, &res_emp, 1, "digest mismatch");
        let res_tb = [
            &base_args[..],
            &["--resume", "--init-sampler", "torsion-bank"],
        ]
        .concat();
        ferrumdock.run_reject(&manifest, &out_res, &res_tb, 1, "digest mismatch");
    }

    // 6. Incompatible CLI combinations exit 2 before running any task.
    let out_bad = dir.0.join("bad");
    for bad in [
        &[
            "--scoring",
            "vinardo",
            "--pose-ranking",
            "empirical-core-v1",
        ][..],
        &["--search-strategy", "lga", "--init-sampler", "torsion-bank"][..],
        &["--pose-ranking", "default", "--pose-ranking-pool", "10"][..],
        &[
            "--pose-ranking",
            "empirical-core-v1",
            "--empirical-refine-evals",
            "16",
        ][..],
    ] {
        let argv = [&base_args[..], bad].concat();
        ferrumdock.run_exit(&manifest, &out_bad, &argv, 2);
        assert!(!out_bad.exists());
    }
}
