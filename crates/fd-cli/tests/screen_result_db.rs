//! Integration tests for `ferrumdock screen --result-db [--store-modes N]`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use arrow_array::{Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

mod support;

const BASE: &str = "screen --backend cpu --seed 2 --exhaustiveness 3 --mc-steps 2 \
    --local-evals 48 --spacing 1 --cpu-threads 2 --num-modes 3";
const FILES: [&str; 4] = ["poses_sdf", "poses_pdbqt", "scores_tsv", "manifest_json"];

fn f3(file: &str) -> String {
    let dir = env!("CARGO_MANIFEST_DIR");
    format!("{dir}/../../fixtures/pdb_complexes/3ptb/{file}")
}

fn task(id: &str, rec: &str, box_field: &str) -> String {
    let lig = f3("ligand.fdmol");
    format!(r#"{{"task_id":"{id}","receptor":"{rec}","ligand":"{lig}",{box_field}}}"#)
}

fn good_task(id: &str) -> String {
    task(
        id,
        &f3("receptor.fdmol"),
        &format!(r#""box_json":"{}""#, f3("box.json")),
    )
}

fn write_manifest(root: &Path, name: &str, tasks: &[String]) -> PathBuf {
    let path = root.join(name);
    fs::write(&path, format!("[{}]", tasks.join(","))).unwrap();
    path
}

fn run_screen(manifest: &Path, out: &Path, extra: &str, code: i32) -> String {
    let [m, o] = [manifest, out].map(|p| p.to_str().unwrap());
    let mut args: Vec<&str> = BASE.split_whitespace().collect();
    args.extend(["--manifest", m, "--out-dir", o]);
    args.extend(extra.split_whitespace());
    let res = support::run(&args);
    let err = String::from_utf8_lossy(&res.stderr);
    assert_eq!(res.status.code(), Some(code), "{err}");
    String::from_utf8(if code == 0 { res.stdout } else { res.stderr }).unwrap()
}

struct Row {
    id: String,
    status: String,
    kind: String,
    modes: u64,
    evals: u64,
    files: [Option<String>; 4], // sdf, pdbqt, scores, manifest
}

fn col<'a, T: 'static>(b: &'a RecordBatch, name: &str) -> &'a T {
    b.column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref()
        .unwrap()
}

fn read_results(out: &Path) -> Vec<Row> {
    let path = out.join("results.parquet");
    assert!(path.is_file() && !out.join("tasks").exists());

    let b = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap()).unwrap();
    let meta = b.metadata();
    assert!(meta.num_row_groups() > 0);
    for rg in meta.row_groups() {
        assert!(rg
            .columns()
            .iter()
            .all(|c| c.compression() != Compression::UNCOMPRESSED));
    }
    let check = |names: &[&str], ty: DataType, opt: bool| {
        for &n in names {
            let f = b.schema().field_with_name(n).unwrap();
            assert_eq!((f.data_type(), f.is_nullable()), (&ty, opt), "{n}");
        }
    };
    check(
        &["task_id", "status", "failure_kind"],
        DataType::Utf8,
        false,
    );
    check(
        &["modes_written", "total_evaluations"],
        DataType::UInt64,
        false,
    );
    check(&FILES, DataType::Utf8, true);

    let mut rows = Vec::new();
    for batch in b.build().unwrap().map(Result::unwrap) {
        let s = |n| col::<StringArray>(&batch, n);
        let u = |n| col::<UInt64Array>(&batch, n);
        for i in 0..batch.num_rows() {
            let opt = |n| (!s(n).is_null(i)).then(|| s(n).value(i).to_owned());
            rows.push(Row {
                id: s("task_id").value(i).to_owned(),
                status: s("status").value(i).to_owned(),
                kind: s("failure_kind").value(i).to_owned(),
                modes: u("modes_written").value(i),
                evals: u("total_evaluations").value(i),
                files: std::array::from_fn(|k| opt(FILES[k])),
            });
        }
    }
    rows
}

fn first_record<'a>(text: &'a str, delim: &str) -> &'a str {
    &text[..text.find(delim).expect(delim) + delim.len()]
}

#[path = "support/sdf.rs"]
mod sdf;
use sdf::{sdf_field, sdf_records};

#[test]
fn result_db_matches_legacy_top1_and_effort() {
    let root = Scratch::new("fd-screen-result-db");
    let manifest = write_manifest(&root.0, "tasks.json", &[good_task("good")]);

    let legacy_dir = root.0.join("legacy");
    run_screen(&manifest, &legacy_dir, "", 0);
    let summary = support::tsv(legacy_dir.join("batch_summary.tsv"));
    assert_eq!(summary.len(), 1);
    let legacy_evals: u64 = summary[0]["total_evaluations"].parse().unwrap();
    let legacy_modes: u64 = summary[0]["modes_written"].parse().unwrap();
    assert!(legacy_evals > 0 && legacy_modes >= 1);

    let lt = legacy_dir.join("tasks/good");
    let read = |f| fs::read_to_string(lt.join(f)).unwrap();
    let [l_sdf, l_pdbqt, l_scores] = ["poses.sdf", "poses.pdbqt", "scores.tsv"].map(read);

    // Default --result-db stores all produced modes without creating tasks/.
    let full_dir = root.0.join("full");
    run_screen(&manifest, &full_dir, "--result-db", 0);
    let [r] = &read_results(&full_dir)[..] else {
        panic!("expected 1 row")
    };
    assert_eq!((&*r.id, &*r.status), ("good", "completed"));
    assert_eq!((r.modes, r.evals), (legacy_modes, legacy_evals));
    assert_eq!(r.files[0].as_deref(), Some(l_sdf.as_str()));
    assert_eq!(r.files[1].as_deref(), Some(l_pdbqt.as_str()));
    assert_eq!(r.files[2].as_deref(), Some(l_scores.as_str()));
    assert!(r.files[3].as_deref().is_some_and(|m| !m.is_empty()));

    // --store-modes 1 keeps identical search effort and stores the exact Top-1 pose.
    let top1_dir = root.0.join("top1");
    run_screen(&manifest, &top1_dir, "--result-db --store-modes 1", 0);
    let [r] = &read_results(&top1_dir)[..] else {
        panic!("expected 1 row")
    };
    assert_eq!(
        (&*r.id, &*r.status, r.modes, r.evals),
        ("good", "completed", 1, legacy_evals)
    );

    let sdf = r.files[0].as_deref().unwrap();
    assert_eq!(sdf.lines().filter(|&l| l == "$$$$").count(), 1);
    assert_eq!(sdf, first_record(&l_sdf, "$$$$\n"));

    let pdbqt = r.files[1].as_deref().unwrap();
    assert_eq!(pdbqt.lines().filter(|l| l.starts_with("MODEL ")).count(), 1);
    assert_eq!(pdbqt, first_record(&l_pdbqt, "ENDMDL\n"));

    let scores: Vec<_> = r.files[2].as_deref().unwrap().lines().collect();
    assert_eq!(scores, l_scores.lines().take(2).collect::<Vec<_>>());
    let m = r.files[3].as_deref().unwrap();
    assert!(m.contains(&format!("\"total_evaluations\": {legacy_evals}")));
}

#[test]
fn result_db_records_failure_no_valid_pose_worker_and_rescore() {
    let root = Scratch::new("fd-screen-result-db-mixed");
    let box_json = format!(r#""box_json":"{}""#, f3("box.json"));
    let missing = task("missing", "missing.fdmol", &box_json);
    let tiny_box = r#""box":{"center":[-1.8555,14.366,16.748],"size":[0.5,0.5,0.5]}"#;
    let tiny = task("tiny", &f3("receptor.fdmol"), tiny_box);
    let manifest = write_manifest(&root.0, "mixed.json", &[missing, tiny, good_task("good")]);

    let out = root.0.join("out");
    let flags = "--result-db --store-modes 1 --output-worker --refine-direct rescore";
    run_screen(&manifest, &out, flags, 1);

    let rows = read_results(&out);
    assert_eq!(rows.len(), 3);
    let find = |id: &str| rows.iter().find(|r| r.id == id).unwrap();

    let f = find("missing");
    assert_eq!((&*f.status, f.modes, f.evals), ("failed", 0, 0));
    assert!(f.files.iter().all(Option::is_none));

    let n = find("tiny");
    assert_eq!(
        (&*n.status, &*n.kind, n.modes),
        ("failed", "no_valid_pose", 0)
    );
    assert!(n.evals > 0 && n.files[0].is_none() && n.files[1].is_none() && n.files[2].is_some());
    assert!(n.files[3].as_deref().unwrap().contains("no_valid_pose"));

    let g = find("good");
    assert_eq!((&*g.status, &*g.kind, g.modes), ("completed", "", 1));
    assert!(g.evals > 0);
    let [sdf, pdbqt, scores, m] = g.files.each_ref().map(|o| o.as_deref().unwrap());
    assert_eq!(sdf.lines().filter(|&l| l == "$$$$").count(), 1);
    assert_eq!(pdbqt.lines().filter(|l| l.starts_with("MODEL ")).count(), 1);
    assert_eq!(scores.lines().count(), 2);
    assert!(
        scores.lines().next().unwrap().contains("direct"),
        "{scores}"
    );
    assert!(m.contains("\"rescore\""));
    let export = |id: &str, name: &str| {
        support::run(&[
            "export",
            out.to_str().unwrap(),
            "--task-id",
            id,
            "--out",
            root.0.join(name).to_str().unwrap(),
        ])
    };
    assert!(export("good", "extracted").status.success());
    for (file, expected) in [
        ("poses.pdbqt", pdbqt),
        ("poses.sdf", sdf),
        ("scores.tsv", scores),
        ("manifest.json", m),
    ] {
        assert_eq!(
            fs::read_to_string(root.0.join("extracted").join(file)).unwrap(),
            expected
        );
    }
    assert!(!export("good", "extracted").status.success());
    assert!(!export("unknown", "unknown").status.success());
    assert!(!root.0.join("unknown").exists());
    assert!(export("tiny", "diagnostic").status.success());
    assert_eq!(fs::read_dir(root.0.join("diagnostic")).unwrap().count(), 2);
    let path = out.join("results.parquet");
    let mut bytes = fs::read(&path).unwrap();
    bytes[8] ^= 1;
    fs::write(path, bytes).unwrap();
    let result = export("good", "bad");
    assert!(
        !result.status.success()
            && String::from_utf8_lossy(&result.stderr).contains("SHA-256 mismatch")
    );
    assert!(!root.0.join("bad").exists());
}

#[test]
fn result_db_rejects_incompatible_and_invalid_flags() {
    let root = Scratch::new("fd-screen-result-db-usage");
    let manifest = write_manifest(&root.0, "tasks.json", &[good_task("good")]);
    let pdir = root.0.join("preview");
    let pdir = format!("--result-db --parquet-dir {}", pdir.display());

    for (label, flags) in [
        ("with-shard", "--result-db --shard-index 0 --shard-count 2"),
        ("with-overwrite", "--result-db --overwrite"),
        ("with-parquet-dir", pdir.as_str()),
        ("store-modes-without-db", "--store-modes 1"),
        ("store-modes-zero", "--result-db --store-modes 0"),
        ("store-modes-negative", "--result-db --store-modes -1"),
    ] {
        let out = root.0.join(label);
        let stderr = run_screen(&manifest, &out, flags, 2);
        assert!(!stderr.trim().is_empty(), "{label}");
        assert!(!out.join("results.parquet").exists() && !out.join("tasks").exists());
    }
}

fn screen_status(manifest: &Path, out: &Path, extra: &str) -> (Option<i32>, String) {
    let [m, o] = [manifest, out].map(|p| p.to_str().unwrap());
    let mut args: Vec<&str> = BASE.split_whitespace().collect();
    args.extend(["--manifest", m, "--out-dir", o]);
    args.extend(extra.split_whitespace());
    let res = support::run(&args);
    (
        res.status.code(),
        String::from_utf8_lossy(&res.stderr).into(),
    )
}

#[test]
fn recovery_profile_counts_barriers_without_changing_results_or_resume_identity() {
    let root = Scratch::new("fd-screen-profile");
    let manifest = write_manifest(&root.0, "tasks.json", &[good_task("good")]);
    let plain = root.0.join("plain");
    let timed = root.0.join("timed");
    let flags = "--result-db --resume --output-worker";
    run_screen(&manifest, &plain, flags, 0);
    run_screen(&manifest, &timed, &format!("{flags} --profile-stages"), 0);
    let batch = |dir: &Path| fs::read_to_string(dir.join("batch_manifest.json")).unwrap();
    assert!(!batch(&plain).contains("recovery_profile"));
    assert!(!batch(&plain).contains("ready_wait"));
    assert!(!batch(&plain).contains("scheduler_drain"));
    let profile = batch(&timed);
    assert!(profile.contains("\"ready_wait_attempts\": 1,"));
    assert!(profile.contains("\"scheduler_drain_samples\": 1,"));
    assert!(profile.contains(concat!(
        "\"scheduler_drain_max\": {\"unfinished\": 0, \"running_batches\": 0, ",
        "\"occupied_slots\": 0, \"grid_pins\": 0, \"pending_loads\": 0, \"work_bytes\": 0}"
    )));
    let wait = profile
        .split_once("\"max_ready_wait_ms\": ")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0
        .parse::<f64>()
        .unwrap();
    assert!(wait.is_finite() && wait >= 0.0);
    assert!(profile.contains("\"result_db_append\""));
    for (key, count) in [
        ("journal_intent_sync", 1),
        ("journal_observe_sync", 1),
        ("journal_commit_sync", 1),
        ("checkpoint_sync", 1),
        ("verify_inputs", 2),
    ] {
        let prefix = format!("\"{key}\": {{\"count\": {count}, \"ms\": ");
        let ms = profile
            .split_once(&prefix)
            .unwrap_or_else(|| panic!("missing {prefix}: {profile}"))
            .1
            .split_once('}')
            .unwrap()
            .0
            .parse::<f64>()
            .unwrap();
        assert!(ms.is_finite() && ms >= 0.0);
    }
    let a = read_results(&plain).remove(0);
    let b = read_results(&timed).remove(0);
    assert_eq!(
        (a.evals, a.modes, &a.files[..3]),
        (b.evals, b.modes, &b.files[..3])
    );
    run_screen(&manifest, &timed, flags, 0);
    assert_eq!(batch(&timed), profile);
}

#[test]
fn result_db_resume_finalized_is_unchanged_and_guarded() {
    let root = Scratch::new("fd-screen-result-db-resume");
    let manifest = write_manifest(&root.0, "tasks.json", &[good_task("good")]);
    let out = root.0.join("out");
    run_screen(&manifest, &out, "--result-db --store-modes 1 --resume", 0);
    let db = out.join("results.parquet");
    let before = fs::read(&db).unwrap();

    run_screen(&manifest, &out, "--result-db --store-modes 1 --resume", 0);
    assert_eq!(fs::read(&db).unwrap(), before);
    assert!(!out.join("tasks").exists());
    let export = |name: &str| {
        support::run(&[
            "export",
            out.to_str().unwrap(),
            "--task-id",
            "good",
            "--out",
            root.0.join(name).to_str().unwrap(),
        ])
    };
    assert!(export("after-resume").status.success());

    let (code, err) = screen_status(&manifest, &out, "--result-db --store-modes 2 --resume");
    assert!(code != Some(0), "{err}");
    assert_eq!(fs::read(&db).unwrap(), before);

    let mut bad = before.clone();
    bad[8] ^= 1;
    fs::write(&db, &bad).unwrap();
    let (code, err) = screen_status(&manifest, &out, "--result-db --store-modes 1 --resume");
    assert!(code != Some(0), "{err}");
    assert!(!out.join("tasks").exists());
}

#[test]
fn profile_without_dispatch_reports_missing_wait_not_zero() {
    let root = Scratch::new("fd-screen-no-ready");
    let missing = task(
        "missing",
        "missing.fdmol",
        &format!(r#""box_json":"{}""#, f3("box.json")),
    );
    let manifest = write_manifest(&root.0, "missing.json", &[missing]);
    let out = root.0.join("out");
    run_screen(&manifest, &out, "--result-db --resume --profile-stages", 1);
    let batch = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
    assert!(batch.contains("\"ready_wait_attempts\": 0,"));
    assert!(batch.contains("\"max_ready_wait_ms\": null,"));
    assert!(batch.contains("\"ready_wait_reason\": \"no-dispatched-attempts\""));
}

#[test]
fn result_db_resume_finalized_keeps_failure_rows() {
    let root = Scratch::new("fd-screen-result-db-resume-mixed");
    let missing = task(
        "missing",
        "missing.fdmol",
        &format!(r#""box_json":"{}""#, f3("box.json")),
    );
    let manifest = write_manifest(&root.0, "mixed.json", &[missing, good_task("good")]);
    let out = root.0.join("out");
    run_screen(&manifest, &out, "--result-db --store-modes 1 --resume", 1);
    let db = out.join("results.parquet");
    let before = fs::read(&db).unwrap();

    let (code, err) = screen_status(&manifest, &out, "--result-db --store-modes 1 --resume");
    assert_eq!(code, Some(1), "{err}");
    assert_eq!(fs::read(&db).unwrap(), before);
    let rows = read_results(&out);
    let status = |id: &str| rows.iter().find(|r| r.id == id).unwrap().status.clone();
    assert_eq!(
        (status("missing").as_str(), status("good").as_str()),
        ("failed", "completed")
    );
}

#[test]
fn result_db_export_top_ligands() {
    let root = Scratch::new("fd-screen-result-db-top-ligands");
    let missing = task(
        "missing",
        "missing.fdmol",
        &format!(r#""box_json":"{}""#, f3("box.json")),
    );
    let manifest = write_manifest(
        &root.0,
        "tasks.json",
        &[good_task("z"), good_task("a"), missing],
    );
    let out = root.0.join("screen");
    run_screen(&manifest, &out, "--result-db", 1);

    let rows = read_results(&out);
    let row = |id: &str| rows.iter().find(|r| r.id == id).unwrap();
    assert!(row("a").modes >= 1);
    assert_eq!(row("a").files[2], row("z").files[2]);

    let export = |extra: &[&str], name: &str| {
        let mut args = vec!["export", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        let dest = root.0.join(name);
        args.extend(["--out", dest.to_str().unwrap()]);
        support::run(&args)
    };
    let check_dir = |name: &str, expected: &[&str]| {
        let dir = root.0.join(name);
        let index = support::tsv(dir.join("index.tsv"));
        let ids: Vec<_> = index.iter().map(|r| r["task_id"].as_str()).collect();
        assert_eq!(ids, expected, "{name}");
        let tasks = dir.join("tasks");
        assert_eq!(fs::read_dir(&tasks).unwrap().count(), expected.len());
        for &id in expected {
            let task_dir = tasks.join(id);
            assert_eq!(fs::read_dir(&task_dir).unwrap().count(), 4);
            for (file, want) in ["poses.sdf", "poses.pdbqt", "scores.tsv", "manifest.json"]
                .into_iter()
                .zip(&row(id).files)
            {
                assert_eq!(
                    fs::read_to_string(task_dir.join(file)).unwrap(),
                    want.as_deref().unwrap()
                );
            }
        }
    };
    let check_sdf = |name: &str, expected: &[&str]| {
        let path = root.0.join(name);
        assert!(path.is_file(), "{name}");
        let text = fs::read_to_string(&path).unwrap();
        let exported = sdf_records(&text);
        let want_total: usize = expected.iter().map(|&id| row(id).modes as usize).sum();
        assert_eq!(exported.len(), want_total, "{name}");
        let mut idx = 0;
        for (rank, &id) in expected.iter().enumerate() {
            let rank_str = (rank + 1).to_string();
            let stored = sdf_records(row(id).files[0].as_deref().unwrap());
            assert_eq!(stored.len(), row(id).modes as usize, "{name}:{id}");
            for (mode, want) in stored.iter().enumerate() {
                let rec = exported[idx];
                idx += 1;
                let ctx = format!("{name}:{id}:mode{}", mode + 1);
                let (rec_mol, _) = rec.split_once("M  END\n").expect(&ctx);
                let (want_mol, _) = want.split_once("M  END\n").expect(&ctx);
                assert_eq!(rec_mol, want_mol, "{ctx}");
                let score = sdf_field(want, "FERRUMDOCK_REPORTED_SCORE");
                assert!(score.is_some(), "{ctx}");
                assert_eq!(sdf_field(rec, "FERRUMDOCK_REPORTED_SCORE"), score, "{ctx}");
                assert_eq!(sdf_field(rec, "FD_TASK_ID"), Some(id), "{ctx}");
                assert_eq!(
                    sdf_field(rec, "FD_TASK_RANK"),
                    Some(rank_str.as_str()),
                    "{ctx}"
                );
                let mode_str = (mode + 1).to_string();
                assert_eq!(sdf_field(rec, "FD_MODE"), Some(mode_str.as_str()), "{ctx}");
            }
        }
        assert_eq!(idx, exported.len(), "{name}");
    };

    support::assert_success(&export(&["--top-ligands", "1"], "top1"));
    check_dir("top1", &["a"]);

    support::assert_success(&export(&["--top-ligands", "5"], "top5"));
    check_dir("top5", &["a", "z"]);

    support::assert_success(&export(&["--top-ligands", "1", "--sdf"], "top1.sdf"));
    check_sdf("top1.sdf", &["a"]);

    support::assert_success(&export(&["--top-ligands", "5", "--sdf"], "top5.sdf"));
    check_sdf("top5.sdf", &["a", "z"]);

    let before = fs::read_to_string(root.0.join("top1/index.tsv")).unwrap();
    assert!(!export(&["--top-ligands", "1"], "top1").status.success());
    assert_eq!(
        fs::read_to_string(root.0.join("top1/index.tsv")).unwrap(),
        before
    );

    let before_sdf = fs::read_to_string(root.0.join("top1.sdf")).unwrap();
    assert!(!export(&["--top-ligands", "1", "--sdf"], "top1.sdf")
        .status
        .success());
    assert_eq!(
        fs::read_to_string(root.0.join("top1.sdf")).unwrap(),
        before_sdf
    );

    for (name, flags) in [
        ("zero", &["--top-ligands", "0"][..]),
        ("with-task-id", &["--top-ligands", "1", "--task-id", "a"]),
        ("with-top-k", &["--top-ligands", "1", "--top-k", "1"]),
        ("sdf-alone.sdf", &["--sdf"]),
        ("sdf-with-task-id.sdf", &["--task-id", "a", "--sdf"]),
        ("sdf-with-top-k.sdf", &["--top-k", "1", "--sdf"]),
    ] {
        let res = export(flags, name);
        assert_eq!(
            res.status.code(),
            Some(2),
            "{name}: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert!(!root.0.join(name).exists(), "{name}");
    }
}

#[test]
fn result_db_progress_reports_mixed_resume_and_rejects_duplicate() {
    let root = Scratch::new("fd-screen-result-db-progress");
    let missing = task(
        "missing",
        "missing.fdmol",
        &format!(r#""box_json":"{}""#, f3("box.json")),
    );
    let manifest = write_manifest(&root.0, "mixed.json", &[good_task("good"), missing]);
    let out = root.0.join("out");
    let flags = "--result-db --resume --progress --output-worker";

    let err = run_screen(&manifest, &out, flags, 1);
    let final_line = err
        .lines()
        .rfind(|line| line.contains("progress 2/2"))
        .unwrap_or_else(|| panic!("missing final progress line in stderr:\n{err}"));
    for token in ["completed=1", "failed=1", "eta_s=0"] {
        assert!(final_line.contains(token), "missing {token} in:\n{err}");
    }

    let replay_err = run_screen(&manifest, &out, flags, 1);
    let replay_line = replay_err
        .lines()
        .rfind(|line| line.contains("progress 2/2"))
        .unwrap_or_else(|| panic!("missing replay progress line in stderr:\n{replay_err}"));
    assert!(
        replay_line.contains("reused=2"),
        "missing reused=2 in:\n{replay_err}"
    );

    let retry = root.0.join("retry");
    let retry_flags = format!("{flags} --retry-failed {}", out.display());
    let journal = fs::read(out.join("journal.jsonl")).unwrap();
    let msg = run_screen(&manifest, &retry, &retry_flags, 1);
    assert!(
        msg.contains("progress 1/1 completed=0 failed=1 reused=0"),
        "{msg}"
    );
    let rows = read_results(&retry);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, "missing");
    assert!(run_screen(&manifest, &retry, &retry_flags, 1).contains("reused=1"));
    assert_eq!(journal, fs::read(out.join("journal.jsonl")).unwrap());
    let rejected = root.0.join("rejected");
    run_screen(&manifest, &out.join("inside"), &retry_flags, 2);
    run_screen(
        &manifest,
        &rejected,
        &format!("{retry_flags} --store-modes 1"),
        1,
    );
    assert!(!rejected.exists());
    fs::write(out.join("results.parquet"), "bad").unwrap();
    assert!(run_screen(&manifest, &rejected, &retry_flags, 1).contains("digest mismatch"));
    assert!(!rejected.exists());
    let dup_out = root.0.join("dup");
    let dup_err = run_screen(&manifest, &dup_out, "--result-db --progress --progress", 2);
    assert!(!dup_err.trim().is_empty());
    assert!(!dup_out.join("results.parquet").exists() && !dup_out.join("tasks").exists());
}

fn cpx_file(cpx: &str, file: &str) -> String {
    let dir = env!("CARGO_MANIFEST_DIR");
    format!("{dir}/../../fixtures/pdb_complexes/{cpx}/{file}")
}

fn cpx_task(id: &str, cpx: &str, seed: u64) -> String {
    format!(
        r#"{{"task_id":"{id}","receptor":"{}","ligand":"{}","box_json":"{}","seed":{seed}}}"#,
        cpx_file(cpx, "receptor.fdmol"),
        cpx_file(cpx, "ligand.fdmol"),
        cpx_file(cpx, "box.json"),
    )
}

fn parse_sdf_coords(record: &str) -> Vec<[f64; 3]> {
    let lines: Vec<&str> = record.lines().collect();
    let counts = lines[3];
    let n_atoms: usize = counts[0..3].trim().parse().unwrap();
    let mut coords = Vec::with_capacity(n_atoms);
    for line in &lines[4..4 + n_atoms] {
        let x: f64 = line[0..10].trim().parse().unwrap();
        let y: f64 = line[10..20].trim().parse().unwrap();
        let z: f64 = line[20..30].trim().parse().unwrap();
        coords.push([x, y, z]);
    }
    coords
}

fn parse_pdbqt_model_coords(text: &str) -> Vec<Vec<[f64; 3]>> {
    let mut models = Vec::new();
    let mut cur: Option<Vec<[f64; 3]>> = None;
    for line in text.lines() {
        if line.starts_with("MODEL ") {
            cur = Some(Vec::new());
        } else if line.starts_with("ENDMDL") {
            if let Some(m) = cur.take() {
                models.push(m);
            }
        } else if (line.starts_with("ATOM  ") || line.starts_with("HETATM")) && line.len() >= 54 {
            if let Some(m) = cur.as_mut() {
                let x: f64 = line[30..38].trim().parse().unwrap();
                let y: f64 = line[38..46].trim().parse().unwrap();
                let z: f64 = line[46..54].trim().parse().unwrap();
                m.push([x, y, z]);
            }
        }
    }
    models
}

fn max_coord_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(p, q)| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn dof_top_export_breaks_cutoff_ties_by_id_not_input_order() {
    let root = Scratch::new("fd-screen-dof-ties");
    let manifest = write_manifest(
        &root.0,
        "ties.json",
        &["z", "x2", "x10", "a"].map(|id| cpx_task(id, "3ptb", 42)),
    );
    let db = root.0.join("db");
    run_screen(
        &manifest,
        &db,
        "--result-db --pose-store dof --store-modes 1",
        0,
    );
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(File::open(db.join("tasks.parquet")).unwrap())
            .unwrap()
            .build()
            .unwrap();
    let mut bits = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let scores = col::<arrow_array::Float64Array>(&batch, "best_score");
        assert_eq!(scores.null_count(), 0);
        bits.extend(scores.values().iter().map(|s| s.to_bits()));
    }
    assert_eq!(bits.len(), 4);
    assert_eq!(bits, [bits[0]; 4]);
    let out = root.0.join("top.sdf");
    let result = support::run(&[
        "export",
        db.to_str().unwrap(),
        "--top-ligands",
        "2",
        "--sdf",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = fs::read_to_string(out).unwrap();
    let records = sdf_records(&text);
    assert_eq!(records.len(), 2);
    for (rec, (id, rank)) in records.iter().zip([("a", "1"), ("x10", "2")]) {
        assert_eq!(sdf_field(rec, "FD_TASK_ID").unwrap(), id);
        assert_eq!(sdf_field(rec, "FD_TASK_RANK").unwrap(), rank);
    }
}

#[test]
fn dof_pose_store_matches_text_store_compresses_and_supports_lazy_export_filters() {
    let root = Scratch::new("fd-screen-dof-parity");
    // 6 tasks sharing 2 unique ligands (3 seeds each) with up to 10 stored modes.
    let manifest = write_manifest(
        &root.0,
        "multi.json",
        &[
            cpx_task("g1", "10gs", 42),
            cpx_task("g2", "10gs", 43),
            cpx_task("g3", "10gs", 44),
            cpx_task("s1", "1stp", 42),
            cpx_task("s2", "1stp", 43),
            cpx_task("s3", "1stp", 44),
        ],
    );

    let run_custom = |out: &Path, extra: &[&str], code: i32| {
        let mut args = vec![
            "screen",
            "--backend",
            "cpu",
            "--exhaustiveness",
            "6",
            "--mc-steps",
            "12",
            "--local-evals",
            "64",
            "--spacing",
            "0.75",
            "--cpu-threads",
            "2",
            "--num-modes",
            "10",
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = support::run(&args);
        let err = String::from_utf8_lossy(&res.stderr);
        assert_eq!(res.status.code(), Some(code), "{err}");
    };

    let text_dir = root.0.join("db_text");
    let dof_dir = root.0.join("db_dof");
    run_custom(
        &text_dir,
        &[
            "--result-db",
            "--pose-store",
            "text",
            "--store-modes",
            "10",
            "--pose-ranking",
            "empirical-core-v1",
        ],
        0,
    );
    run_custom(
        &dof_dir,
        &[
            "--result-db",
            "--pose-store",
            "dof",
            "--store-modes",
            "10",
            "--pose-ranking",
            "empirical-core-v1",
        ],
        0,
    );

    // Check dof-v1 file layout, batch_manifest provenance, and deduplicated molecules.
    assert!(dof_dir.join("tasks.parquet").is_file());
    assert!(dof_dir.join("molecules.parquet").is_file());
    assert!(dof_dir.join("poses.parquet").is_file());
    assert!(!dof_dir.join("results.parquet").exists());
    assert!(!dof_dir.join("tasks").exists());
    let bm = fs::read_to_string(dof_dir.join("batch_manifest.json")).unwrap();
    assert!(bm.contains("\"result_db_format\": \"dof-v1\""));
    assert!(bm.contains("\"result_db_tasks_sha256\":"));
    assert!(bm.contains("\"result_db_molecules_sha256\":"));
    assert!(bm.contains("\"result_db_poses_sha256\":"));

    let mol_rows = ParquetRecordBatchReaderBuilder::try_new(
        File::open(dof_dir.join("molecules.parquet")).unwrap(),
    )
    .unwrap()
    .metadata()
    .file_metadata()
    .num_rows();
    assert_eq!(
        mol_rows, 2,
        "6 tasks sharing 2 ligands must deduplicate to 2 rows"
    );

    let task_rows = ParquetRecordBatchReaderBuilder::try_new(
        File::open(dof_dir.join("tasks.parquet")).unwrap(),
    )
    .unwrap()
    .metadata()
    .file_metadata()
    .num_rows();
    assert_eq!(task_rows, 6);

    // Verify storage savings: dof (tasks+molecules+poses) vs text (results.parquet).
    let text_bytes = fs::metadata(text_dir.join("results.parquet"))
        .unwrap()
        .len();
    let dof_bytes = ["tasks.parquet", "molecules.parquet", "poses.parquet"]
        .iter()
        .map(|f| fs::metadata(dof_dir.join(f)).unwrap().len())
        .sum::<u64>();
    let poses_only_bytes = fs::metadata(dof_dir.join("poses.parquet")).unwrap().len();
    assert!(
        dof_bytes < text_bytes,
        "expected DOF store ({dof_bytes} B; poses={poses_only_bytes} B) < text store ({text_bytes} B)"
    );

    // Exact score & < 1e-3 A coordinate parity across ALL modes in SDF and PDBQT.
    for tid in ["g1", "s1"] {
        let exp_text = root.0.join(format!("exp_text_{tid}"));
        let exp_dof = root.0.join(format!("exp_dof_{tid}"));
        for (src, dst) in [(&text_dir, &exp_text), (&dof_dir, &exp_dof)] {
            let r = support::run(&[
                "export",
                src.to_str().unwrap(),
                "--task-id",
                tid,
                "--out",
                dst.to_str().unwrap(),
            ]);
            assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        }
        let sdf_t = fs::read_to_string(exp_text.join("poses.sdf")).unwrap();
        let sdf_d = fs::read_to_string(exp_dof.join("poses.sdf")).unwrap();
        let recs_t = sdf_records(&sdf_t);
        let recs_d = sdf_records(&sdf_d);
        assert_eq!(recs_t.len(), recs_d.len());
        assert!(recs_d.len() >= 2, "{tid}: expected multiple modes");
        for (rt, rd) in recs_t.iter().zip(recs_d.iter()) {
            let st: f64 = sdf_field(rt, "FERRUMDOCK_REPORTED_SCORE")
                .unwrap()
                .parse()
                .unwrap();
            let sd: f64 = sdf_field(rd, "reported_score").unwrap().parse().unwrap();
            assert!((st - sd).abs() < 1e-5, "{tid}: score {st} vs {sd}");
            assert_eq!(sdf_field(rd, "task_id"), Some(tid));
            for (stored, text) in [
                ("rank", "FERRUMDOCK_RANK"),
                ("reported_score", "FERRUMDOCK_REPORTED_SCORE"),
                ("vina_inter", "FERRUMDOCK_INTERMOLECULAR"),
                ("vina_intra", "FERRUMDOCK_INTRAMOLECULAR"),
                ("rmsd_from_best", "FERRUMDOCK_RMSD_FROM_BEST"),
            ] {
                assert_eq!(
                    sdf_field(rd, stored).unwrap(),
                    sdf_field(rt, text).unwrap(),
                    "{tid}: {stored}"
                );
            }
            assert!(sdf_field(rd, "empirical_score")
                .unwrap()
                .parse::<f64>()
                .unwrap()
                .is_finite());
            let max_err = max_coord_diff(&parse_sdf_coords(rt), &parse_sdf_coords(rd));
            assert!(
                max_err < 5e-4,
                "{tid}: SDF reconstructed max coord diff {max_err:.6} A >= 5e-4 A"
            );
        }

        let pdbqt_t =
            parse_pdbqt_model_coords(&fs::read_to_string(exp_text.join("poses.pdbqt")).unwrap());
        let pdbqt_d =
            parse_pdbqt_model_coords(&fs::read_to_string(exp_dof.join("poses.pdbqt")).unwrap());
        assert_eq!(pdbqt_t.len(), pdbqt_d.len());
        for (mt, md) in pdbqt_t.iter().zip(pdbqt_d.iter()) {
            // PDBQT formats coordinates to 3 decimal places (0.001 A ULP); an f32 DOF
            // difference of ~1e-6 A across a .xxx5 midpoint can flip by 1 ULP (0.001 A).
            let max_axis = mt
                .iter()
                .zip(md.iter())
                .flat_map(|(p, q)| {
                    [
                        (p[0] - q[0]).abs(),
                        (p[1] - q[1]).abs(),
                        (p[2] - q[2]).abs(),
                    ]
                })
                .fold(0.0_f64, f64::max);
            assert!(
                max_axis <= 1.001e-3,
                "{tid}: PDBQT reconstructed max axis diff {max_axis:.6} A > 1 ULP (0.001 A)"
            );
        }
    }

    // Export filters: --modes-per-ligand 2 & --max-score on both --sdf and dir export.
    let hits_sdf = root.0.join("top3_m2.sdf");
    let r = support::run(&[
        "export",
        dof_dir.to_str().unwrap(),
        "--top-ligands",
        "3",
        "--sdf",
        "--modes-per-ligand",
        "2",
        "--out",
        hits_sdf.to_str().unwrap(),
    ]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let hits_text = fs::read_to_string(&hits_sdf).unwrap();
    let recs = sdf_records(&hits_text);
    assert!(!recs.is_empty() && recs.len() <= 6);
    for rec in &recs {
        let rank: usize = sdf_field(rec, "rank").unwrap().parse().unwrap();
        assert!(rank <= 2, "expected rank <= 2, got {rank}");
        assert!(sdf_field(rec, "FD_TASK_ID").is_some());
        assert!(sdf_field(rec, "empirical_score").is_some());
    }

    // --max-score filters out poses above threshold (and rejects impossible cutoff).
    let best_s: f64 = sdf_field(recs[0], "reported_score")
        .unwrap()
        .parse()
        .unwrap();
    let max_ok = root.0.join("max_ok.sdf");
    let r_ok = support::run(&[
        "export",
        dof_dir.to_str().unwrap(),
        "--top-ligands",
        "6",
        "--sdf",
        "--max-score",
        &format!("{:.4}", best_s + 0.05),
        "--out",
        max_ok.to_str().unwrap(),
    ]);
    assert!(
        r_ok.status.success(),
        "{}",
        String::from_utf8_lossy(&r_ok.stderr)
    );
    for rec in sdf_records(&fs::read_to_string(&max_ok).unwrap()) {
        let sc: f64 = sdf_field(rec, "reported_score").unwrap().parse().unwrap();
        assert!(sc <= best_s + 0.05 + 1e-6);
    }
    let max_none = root.0.join("max_none.sdf");
    let r_none = support::run(&[
        "export",
        dof_dir.to_str().unwrap(),
        "--top-ligands",
        "6",
        "--sdf",
        "--max-score",
        "-999.0",
        "--out",
        max_none.to_str().unwrap(),
    ]);
    assert_eq!(r_none.status.code(), Some(1));
    assert!(!max_none.exists());

    // --store-energy-window keeps rank 1 and drops poses > window above rank 1.
    let win_dir = root.0.join("db_dof_win");
    run_custom(
        &win_dir,
        &[
            "--result-db",
            "--pose-store",
            "dof",
            "--store-modes",
            "10",
            "--store-energy-window",
            "0.25",
        ],
        0,
    );
    let exp_win = root.0.join("exp_win_g1");
    let rw = support::run(&[
        "export",
        win_dir.to_str().unwrap(),
        "--task-id",
        "g1",
        "--out",
        exp_win.to_str().unwrap(),
    ]);
    assert!(
        rw.status.success(),
        "{}",
        String::from_utf8_lossy(&rw.stderr)
    );
    let win_text = fs::read_to_string(exp_win.join("poses.sdf")).unwrap();
    let win_recs = sdf_records(&win_text);
    assert!(!win_recs.is_empty());
    let win_best: f64 = sdf_field(win_recs[0], "reported_score")
        .unwrap()
        .parse()
        .unwrap();
    for rec in &win_recs[1..] {
        let sc: f64 = sdf_field(rec, "reported_score").unwrap().parse().unwrap();
        assert!(
            sc - win_best <= 0.25 + 1e-5,
            "stored pose exceeded window: {sc} vs best {win_best}"
        );
    }

    // Tamper detection on poses.parquet fails closed before decoding.
    let mut tampered = fs::read(dof_dir.join("poses.parquet")).unwrap();
    tampered[0] ^= 0xff;
    fs::write(dof_dir.join("poses.parquet"), tampered).unwrap();
    let bad_exp = root.0.join("tampered_exp");
    let rt = support::run(&[
        "export",
        dof_dir.to_str().unwrap(),
        "--task-id",
        "g1",
        "--out",
        bad_exp.to_str().unwrap(),
    ]);
    assert_eq!(rt.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&rt.stderr).contains("SHA-256 mismatch"));
    assert!(!bad_exp.exists());
}

#[test]
fn dof_pose_store_preserves_failed_tasks_and_rejects_invalid_flags_with_exit_2() {
    let root = Scratch::new("fd-screen-dof-mixed-neg");
    let box_json = format!(r#""box_json":"{}""#, f3("box.json"));
    let missing = task("missing", "missing.fdmol", &box_json);
    let tiny_box = r#""box":{"center":[-1.8555,14.366,16.748],"size":[0.5,0.5,0.5]}"#;
    let tiny = task("tiny", &f3("receptor.fdmol"), tiny_box);
    let manifest = write_manifest(&root.0, "mixed.json", &[missing, tiny, good_task("good")]);

    let out = root.0.join("mixed_dof");
    run_screen(&manifest, &out, "--result-db --pose-store dof", 1);
    let task_rows =
        ParquetRecordBatchReaderBuilder::try_new(File::open(out.join("tasks.parquet")).unwrap())
            .unwrap()
            .metadata()
            .file_metadata()
            .num_rows();
    assert_eq!(
        task_rows, 3,
        "all 3 tasks including failures must be recorded"
    );
    let exp_good = root.0.join("exp_good");
    let rg = support::run(&[
        "export",
        out.to_str().unwrap(),
        "--task-id",
        "good",
        "--out",
        exp_good.to_str().unwrap(),
    ]);
    assert!(
        rg.status.success(),
        "{}",
        String::from_utf8_lossy(&rg.stderr)
    );
    let exp_fail = root.0.join("exp_fail");
    let rf = support::run(&[
        "export",
        out.to_str().unwrap(),
        "--task-id",
        "missing",
        "--out",
        exp_fail.to_str().unwrap(),
    ]);
    assert_eq!(rf.status.code(), Some(1));

    // Exit-2 negative controls on screen flags.
    for (idx, bad) in [
        "--pose-store dof",
        "--result-db --pose-store bogus",
        "--result-db --pose-store dof --resume",
        "--store-energy-window 2.0",
        "--result-db --store-energy-window 0",
        "--result-db --store-energy-window -1.5",
        "--result-db --store-energy-window nan",
    ]
    .iter()
    .enumerate()
    {
        let bad_out = root.0.join(format!("bad-{idx}"));
        run_screen(&manifest, &bad_out, bad, 2);
        assert!(!bad_out.exists());
    }

    // Exit-2 negative controls on export flags.
    for bad in [
        &[
            "export",
            out.to_str().unwrap(),
            "--task-id",
            "good",
            "--modes-per-ligand",
            "0",
            "--out",
            root.0.join("e1").to_str().unwrap(),
        ][..],
        &[
            "export",
            out.to_str().unwrap(),
            "--task-id",
            "good",
            "--max-score",
            "nan",
            "--out",
            root.0.join("e2").to_str().unwrap(),
        ][..],
        &[
            "export",
            out.to_str().unwrap(),
            "--modes-per-ligand",
            "2",
            "--out",
            root.0.join("e3").to_str().unwrap(),
        ][..],
    ] {
        let r = support::run(bad);
        assert_eq!(
            r.status.code(),
            Some(2),
            "{bad:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}
