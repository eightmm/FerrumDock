"""Device-free tests of workload construction and audit logic using synthetic metadata."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screen_single_gpu as bench


class SingleGpuScreen(unittest.TestCase):
    def test_plan_has_shared_grid_distinct_ligands_and_default_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "plan"
            with patch.object(sys, "argv", ["bench", "--out", str(root), "--plan-only"]), \
                    patch.object(bench, "physical_devices", side_effect=AssertionError), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(bench.main(), 0)
            report = bench.read_json(root / "report.json")
            rows = bench.read_json(root / "tasks.json")["tasks"]
            self.assertEqual(report["status"], "planned")
            self.assertFalse(report["trials"])
            self.assertEqual(len(rows), len({r["task_id"] for r in rows}))
            self.assertEqual(len({(r["receptor"], r["box_json"]) for r in rows}), 1)
            self.assertEqual(len({r["ligand"] for r in rows}), 4)
            for task in rows:
                self.assertEqual(set(task), {"receptor", "box_json", "ligand", "task_id", "seed"})
                self.assertIn(str(Path(task["ligand"]).with_suffix(".pdbqt")), report["input_sha256"])
            auto = bench.command("bin", "tasks", "out", "auto")
            solo = bench.command("bin", "tasks", "out", "solo")
            self.assertEqual(solo, auto + ["--max-inflight", "1"])
            self.assertNotIn("--exhaustiveness", auto)
            self.assertNotIn("--ragged-mc", auto)

    def test_custom_manifest_rejects_effort_overrides_and_duplicate_ids(self):
        tasks = bench.default_tasks()[:2]
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "custom.json"
            bench.write_json(manifest, {"tasks": tasks})
            self.assertEqual(bench.workload(manifest), tasks)
            for invalid in ([tasks[0], tasks[0]], [tasks[0], dict(tasks[1], exhaustiveness=2)]):
                bench.write_json(manifest, {"tasks": invalid})
                with self.assertRaises(ValueError):
                    bench.workload(manifest)

    def test_mixed_coverage_and_provenance_use_actual_task_runs(self):
        tasks = bench.default_tasks()[:3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for i, task in enumerate(tasks):
                task_dir = root / "tasks" / task["task_id"]
                task_dir.mkdir(parents=True)
                artifacts = []
                for name in bench.ARTIFACTS:
                    path = task_dir / name
                    path.write_bytes(name.encode())
                    artifacts.append({"path": name, "bytes": path.stat().st_size, "sha256": bench.digest(path)})
                run = {"status": "completed", "effort": {"total_evaluations": 99}, "pose_geometry": {},
                       "artifacts": artifacts, "poses": [{"rank": 1}], "box": {"size": [20, 20, 20]},
                       "inputs": {r: {"fdmol_path": task[r]} for r in ("ligand", "receptor")},
                       "configuration": {"exhaustiveness": 8, "backend": "cuda", "seed": task["seed"],
                                         "config_sha256": "config", "rng_policy": "pcg64-host-v1",
                                         "search_strategy": "mc-chains@1", "search_execution": "host-mc"},
                       "cuda_execution": {"device_ordinal": 0, "ptx_sha256": "ptx",
                                          "kernel_mapping": "warp-per-pose" if i == 2 else "ragged-thread-per-pose"}}
                bench.write_json(task_dir / "manifest.json", run)
                rows.append(dict(status="completed", total_evaluations=99, evaluations_complete=True,
                                 task_id=task["task_id"], seed=task["seed"], device_ordinal=0,
                                 modes_written=1, best_reported_score=-1))
            prep = dict(prefetched_tasks=2, inline_fallback_tasks=1, discarded_prefetch_ms=0.15)
            batch = {"configuration": dict(prep_prefetch=True, output_worker=True), "input_preparation": prep,
                     "accounting": dict(completed=3, failed=0, cancelled=0, credits_released=True,
                                        pipeline_drained=True), "tasks": rows, "stage_timing_ms": {},
                     "batches": dict(max_tasks=3, packed_tasks=3, ragged_packed_launches=4, ragged_packed_tasks=2)}
            bench.write_json(root / "batch_manifest.json", batch)
            before, details = bench.audit_trial(root, tasks, "ptx", "auto")
            self.assertEqual(details["mixed_fraction"], 2 / 3)
            self.assertEqual(details["input_preparation"], prep)
            self.assertTrue(details["workers"]["output_worker"])
            for enabled, prefetched, fallback, discarded in [
                    (True, 2, 0, 0), (False, 3, 0, 0), (False, 0, 0, 1), (True, -1, 4, 0)]:
                batch["configuration"]["prep_prefetch"] = enabled
                batch["input_preparation"] = dict(prefetched_tasks=prefetched, inline_fallback_tasks=fallback,
                                                   discarded_prefetch_ms=discarded)
                bench.write_json(root / "batch_manifest.json", batch)
                with self.assertRaisesRegex(ValueError, "input preparation telemetry"):
                    bench.audit_trial(root, tasks, "ptx", "auto")
            batch["configuration"]["prep_prefetch"] = False
            batch["input_preparation"] = dict(prefetched_tasks=0, inline_fallback_tasks=0, discarded_prefetch_ms=0)
            bench.write_json(root / "batch_manifest.json", batch)
            _, disabled = bench.audit_trial(root, tasks, "ptx", "auto")
            self.assertFalse(disabled["workers"]["prep_prefetch"])
            with self.assertRaisesRegex(ValueError, "solo width"):
                bench.audit_trial(root, tasks, "ptx", "solo")
            rows[0]["evaluations_complete"] = False
            bench.write_json(root / "batch_manifest.json", batch)
            with self.assertRaisesRegex(ValueError, "verified results"):
                bench.audit_trial(root, tasks, "ptx", "auto")
            rows[0]["evaluations_complete"] = True
            batch["batches"]["ragged_packed_tasks"] = 3
            bench.write_json(root / "batch_manifest.json", batch)
            with self.assertRaisesRegex(ValueError, "telemetry"):
                bench.audit_trial(root, tasks, "ptx", "auto")
            batch["batches"]["ragged_packed_tasks"] = 2
            bench.write_json(root / "batch_manifest.json", batch)
            task_dir = root / "tasks" / tasks[0]["task_id"]
            path = task_dir / "poses.sdf"
            path.write_text("changed!")
            with self.assertRaisesRegex(ValueError, "artifact does not match"):
                bench.audit_trial(root, tasks, "ptx", "auto")
            run = bench.read_json(task_dir / "manifest.json")
            next(a for a in run["artifacts"] if a["path"] == "poses.sdf").update(
                sha256=bench.digest(path), bytes=path.stat().st_size)
            bench.write_json(task_dir / "manifest.json", run)
            after, _ = bench.audit_trial(root, tasks, "ptx", "auto")
            with self.assertRaisesRegex(ValueError, "artifacts"):
                bench.compare(before, after)
