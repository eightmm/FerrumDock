"""P9 throughput runner fails closed. Fake ferrumdock and nvidia-smi; no GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "empirical_scoring/run_throughput_bench.py"

FAKE_BIN = r'''
import hashlib, json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
command = args[0]
mode = os.environ.get("FAKE_MODE", "ok")
if "--help" in args:
    flags = ("--receptor --ligand --box-json --backend --scoring --seed --exhaustiveness "
             "--mc-steps --local-evals --cpu-threads --overwrite --out-dir --pose-ranking "
             "--manifest --policy-preset --num-modes --result-db").split()
    if mode == "no_result_db_flag":
        flags.remove("--result-db")
    print(" ".join("[%s VALUE]" % flag for flag in flags))
    raise SystemExit(0)

def value(flag):
    return args[args.index(flag) + 1]

out = Path(value("--out-dir"))
out.mkdir(parents=True, exist_ok=True)
backend = value("--backend")
if command == "dock":
    if mode == "dock_fail":
        print("dock-out-marker")
        print("dock-err-marker", file=sys.stderr)
        raise SystemExit(3)
    recorded = "cpu" if mode == "dock_cpu_fallback" else backend
    (out / "manifest.json").write_text(json.dumps(
        {"status": "completed", "configuration": {"backend": recorded}}))
    raise SystemExit(0)

measured = "-rep" in out.name
if mode == "screen_fail" or (mode == "measured_fail" and measured):
    print("screen-out-marker")
    print("screen-err-marker", file=sys.stderr)
    raise SystemExit(1)
if mode == "screen_oom":
    print("task task-0000: failed (search): cuMemAlloc_v2 failed with CUDA error 2", file=sys.stderr)
    raise SystemExit(1)
if mode == "screen_timeout":
    print("before-hang", flush=True)
    time.sleep(60)
Path(os.environ["FAKE_PIDFILE"]).write_text("%d, 1234\n" % os.getpid())
time.sleep(0.2)
tasks = json.loads(Path(value("--manifest")).read_text())["tasks"]
recorded = "cpu" if mode == "screen_cpu_fallback" else backend
rows = ["task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written"]
if mode != "empty_rows":
    rows += ["%s\tcompleted\t\t-1.0\t3" % task["task_id"] for task in tasks]
(out / "batch_summary.tsv").write_text("\n".join(rows) + "\n")
db = b'PAR1mock' + (4).to_bytes(4,'little') + b'PAR1'
(out / 'results.parquet').write_bytes(db[:4] if mode == 'truncated' else db)
if mode != "no_batch":
    (out / "batch_manifest.json").write_text(json.dumps({
        "schema_version": "fd-screen-batch-v1", "result_db_sha256": hashlib.sha256(db).hexdigest(),
        "configuration": {"backend": recorded, "cuda_kernels": "k", "cuda_mapping": "warp-per-chain",
                          "device_ordinals": [0]},
        "accounting": {"tasks_total": len(tasks), "completed": len(tasks), "failed": 0, "cancelled": 0},
        "batches": {"workspace_oom_splits": 2, "workspace_oom_exact_retries": 3, "grid_oom_exact_retries": 4} if mode == "oom_split" else {"workspace_oom_splits": 0},
    }))
'''


class ThroughputBench(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / "ferrumdock"
        self.binary.write_text(f"#!{sys.executable}\n{FAKE_BIN}")
        smi = self.root / "nvidia-smi"
        smi.write_text('#!/bin/sh\n[ -f "$FAKE_PIDFILE" ] && cat "$FAKE_PIDFILE"\nexit 0\n')
        for path in (self.binary, smi):
            path.chmod(0o755)
        self.out = self.root / "out"
        self.timer = self.root / 'fake time'
        self.timer.write_text(f'#!{sys.executable}\n' + r'''
import os, sys
if sys.argv[1:] == ['--version']:
    print('GNU Time test fixture')
    sys.exit()
assert sys.argv[1:3] == ['-v', '-o']
with open(sys.argv[3], 'w') as f:
    print('Maximum resident set size (kbytes): 1024', file=f)
os.execvp(sys.argv[4], sys.argv[4:])
''')
        self.timer.chmod(0o755)

    def run_bench(self, mode="ok", *extra):
        env = dict(os.environ, FAKE_MODE=mode, FAKE_PIDFILE=str(self.root / "pid"),
                   FD_GNU_TIME=str(self.timer),
                   PATH=f"{self.root}{os.pathsep}{os.environ['PATH']}")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--base-bin", str(self.binary), "--new-bin",
             str(self.binary), "--out-dir", str(self.out), *extra],
            env=env, capture_output=True, text=True, timeout=120)

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())

    def attempts(self):
        return [json.loads(line) for line in (self.out / "attempts.jsonl").read_text().splitlines()]

    def assert_failed(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.summary()["status"], "failed")
        self.assertTrue(self.summary()["failures"])

    def screen_failure_statuses(self):
        return {a["status"] for a in self.attempts()
                if a["name"].startswith("screen-") and a["status"] != "ok"}

    def test_missing_timer_fails_before_engine(self):
        self.assert_failed(self.run_bench('ok', '--time-bin', str(self.root/'absent')))
        attempt, = self.attempts()
        self.assertEqual(attempt['name'], 'preflight-time')
        self.assertIsNone(attempt['returncode'])
        self.assertIsNone(attempt['wall_ms'])
        self.assertIn('absent', attempt['error'])

    def test_incompatible_timer_refused_even_when_version_claims_gnu(self):
        self.timer.write_text('#!/bin/sh\necho GNU Time\n')
        self.assert_failed(self.run_bench('no_result_db_flag'))
        attempt, = self.attempts()
        self.assertEqual(attempt['name'], 'preflight-time')
        self.assertEqual(attempt['returncode'], 0)

    def test_truncated_database_not_counted(self):
        self.assert_failed(self.run_bench('truncated', '--screen-repeats', '1'))
        self.assertEqual(self.screen_failure_statuses(), {'invalid_output'})
        self.assertFalse(self.summary()['cuda_screen_throughput'])

    def test_all_screen_warmups_failing_is_not_success(self):
        result = self.run_bench("screen_fail")
        self.assertNotEqual(result.returncode, 0,
                            "all screen warmups failed but the runner exited 0:\n" + result.stdout)
        self.assert_failed(result)
        self.assertEqual(self.summary()["cuda_screen_throughput"], [])
        failed = [a for a in self.attempts() if a["status"] != "ok"]
        self.assertEqual([a["name"] for a in failed],
                         ["screen-1-warmup", "screen-32-warmup", "screen-256-warmup"])
        for attempt in failed:
            self.assertEqual(attempt["returncode"], 1)
            self.assertIn("screen-out-marker", (self.out / attempt["stdout"]).read_text())
            self.assertIn("screen-err-marker", (self.out / attempt["stderr"]).read_text())

    def test_dock_warmup_failure_keeps_attempt_evidence(self):
        result = self.run_bench("dock_fail")
        self.assert_failed(result)
        attempt = next(a for a in self.attempts() if a["status"] != "ok")
        self.assertEqual(attempt["returncode"], 3)
        self.assertIn("dock-out-marker", (self.out / attempt["stdout"]).read_text())
        self.assertIn("dock-err-marker", (self.out / attempt["stderr"]).read_text())
        self.assertEqual(self.summary()["g0_off_overhead"], [])

    def test_measured_failure_publishes_no_throughput(self):
        self.assert_failed(self.run_bench("measured_fail"))
        self.assertEqual(self.summary()["cuda_screen_throughput"], [])

    def test_success_reports_cold_process_samples_and_process_memory(self):
        result = self.run_bench("ok")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = self.summary()
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["failures"], [])
        self.assertEqual(len(summary["g0_off_overhead"]), 4)
        rows = summary["cuda_screen_throughput"]
        self.assertEqual([r["ligands"] for r in rows], [1, 32, 256])
        for row in rows:
            self.assertEqual(row["process_mode"], "cold")
            self.assertIn("cold_process_ligands_per_s", row)
            self.assertNotIn("ligands_per_s", row)
            self.assertIsNone(row["p95_wall_s"])
            self.assertEqual(row["max_wall_s"], max(row["samples_wall_s"]))
            self.assertGreater(row["peak_rss_mib"], 0)
            self.assertEqual(row["peak_process_vram_mib"], 1234)
            self.assertEqual(row["workspace_oom_splits"], 0)
            self.assertEqual(row["workspace_oom_exact_retries"], 0)
            self.assertEqual(row["grid_oom_exact_retries"], 0)

    def test_missing_batch_manifest_fails(self):
        self.assert_failed(self.run_bench("no_batch"))
        self.assertEqual(self.screen_failure_statuses(), {"invalid_output"})

    def test_empty_batch_rows_fail(self):
        self.assert_failed(self.run_bench("empty_rows"))
        self.assertEqual(self.screen_failure_statuses(), {"invalid_output"})

    def test_screen_cpu_fallback_fails(self):
        self.assert_failed(self.run_bench("screen_cpu_fallback"))
        self.assertEqual(self.screen_failure_statuses(), {"invalid_output"})

    def test_dock_cpu_fallback_fails(self):
        self.assert_failed(self.run_bench("dock_cpu_fallback"))

    def test_unsupported_option_fails_preflight_before_any_run(self):
        self.assert_failed(self.run_bench("no_result_db_flag"))
        self.assertIn("--result-db", " ".join(self.summary()["failures"]))
        self.assertTrue(all(a["name"].startswith("preflight-") for a in self.attempts()))

    def test_oom_is_classified(self):
        self.assert_failed(self.run_bench("screen_oom"))
        self.assertEqual(self.screen_failure_statuses(), {"oom"})

    def test_timeout_is_classified_and_keeps_partial_output(self):
        self.assert_failed(self.run_bench("screen_timeout", "--timeout-s", "1"))
        self.assertEqual(self.screen_failure_statuses(), {"timeout"})
        attempt = next(a for a in self.attempts() if a["status"] == "timeout")
        self.assertIn("before-hang", (self.out / attempt["stdout"]).read_text())
        self.assertNotEqual(attempt["returncode"], 0)

    def test_engine_oom_splits_are_reported(self):
        result = self.run_bench("oom_split")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for row in self.summary()["cuda_screen_throughput"]:
            self.assertEqual(row["workspace_oom_splits"], 2 * row["repeats"])
            self.assertEqual(row["workspace_oom_exact_retries"], 3 * row["repeats"])
            self.assertEqual(row["grid_oom_exact_retries"], 4 * row["repeats"])

    def test_check_screen_validates_required_and_optional_oom_counters(self):
        import hashlib
        spec = importlib.util.spec_from_file_location("throughput_bench", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        db = b"PAR1mock" + (4).to_bytes(4, "little") + b"PAR1"
        digest = hashlib.sha256(db).hexdigest()

        def make_out(batches, include_batches=True):
            out = self.root / f"check-{abs(hash((include_batches, repr(batches))))}"
            out.mkdir(exist_ok=True)
            (out / "batch_summary.tsv").write_text(
                "task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written\n"
                "task-0000\tcompleted\t\t-1.0\t3\n"
            )
            (out / "results.parquet").write_bytes(db)
            manifest = {
                "schema_version": "fd-screen-batch-v1",
                "result_db_sha256": digest,
                "configuration": {
                    "backend": "cuda", "cuda_kernels": "k",
                    "cuda_mapping": "warp-per-chain", "device_ordinals": [0],
                },
                "accounting": {"tasks_total": 1, "completed": 1, "failed": 0, "cancelled": 0},
            }
            if include_batches:
                manifest["batches"] = batches
            (out / "batch_manifest.json").write_text(json.dumps(manifest))
            return out

        rec = {}
        module.check_screen(make_out({"workspace_oom_splits": 0}), ["task-0000"], rec)
        self.assertEqual(rec, {"workspace_oom_splits": 0, "workspace_oom_exact_retries": 0, "grid_oom_exact_retries": 0})
        rec = {}
        module.check_screen(
            make_out({"workspace_oom_splits": 1, "workspace_oom_exact_retries": 2, "grid_oom_exact_retries": 3}),
            ["task-0000"], rec,
        )
        self.assertEqual(rec, {"workspace_oom_splits": 1, "workspace_oom_exact_retries": 2, "grid_oom_exact_retries": 3})
        with self.assertRaises(ValueError):
            module.check_screen(make_out(None, include_batches=False), ["task-0000"], {})
        for invalid in (None, {}):
            with self.assertRaises(ValueError):
                module.check_screen(make_out(invalid), ["task-0000"], {})
        for key in ("workspace_oom_splits", "workspace_oom_exact_retries", "grid_oom_exact_retries"):
            for value in (None, False, True, -1, 0.0, "0"):
                batches = {"workspace_oom_splits": 0, key: value}
                with self.assertRaises(ValueError):
                    module.check_screen(make_out(batches), ["task-0000"], {})

    def test_previous_evidence_is_not_overwritten(self):
        self.out.mkdir()
        (self.out / "summary.json").write_text("historical\n")
        self.assertNotEqual(self.run_bench("ok").returncode, 0)
        self.assertEqual((self.out / "summary.json").read_text(), "historical\n")

    def test_p95_needs_one_hundred_samples_and_uses_nearest_rank(self):
        spec = importlib.util.spec_from_file_location("throughput_bench", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIsNone(module.p95([1.0] * 19))
        for n in (20, 40, 99):
            self.assertIsNone(module.p95([1.0] * n))
        self.assertEqual(module.p95([float(i) for i in range(100, 0, -1)]), 95.0)
        self.assertEqual(module.p95([float(i) for i in range(1, 102)]), 96.0)


if __name__ == "__main__":
    unittest.main()
