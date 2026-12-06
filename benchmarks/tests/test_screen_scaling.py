"""CPU checks for the physical screening report. No GPU results are simulated."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / "screen_scaling.py"
spec = importlib.util.spec_from_file_location("screen_scaling", path)
scaling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scaling)


class Qualification(unittest.TestCase):
    def test_strong_and_weak_share_the_same_task_identities(self):
        cases = scaling.tasks(16)
        self.assertEqual(scaling.tasks(8), cases[:8])
        self.assertEqual(len({case["task_id"] for case in cases}), 16)
        self.assertEqual(len({(case["ligand"], case["seed"]) for case in cases}), 16)

    def test_scientific_changes_fail_even_if_throughput_is_higher(self):
        with self.assertRaisesRegex(ValueError, "a differs.*effort"):
            scaling.compare({"a": {"effort": 11}}, {"a": {"effort": 10}})

    def test_missing_duplicate_and_unused_devices_fail(self):
        planned = scaling.tasks(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for case in planned:
                tid = case["task_id"]
                rows.append(dict(task_id=tid, seed=case["seed"], device_ordinal=0,
                                 status="completed", total_evaluations=9, modes_written=1,
                                 best_reported_score=-3.5))
                target = root / "tasks" / tid
                target.mkdir(parents=True)
                for name in scaling.ARTIFACTS:
                    (target / name).write_text(tid)
                scaling.write_json(target / "manifest.json", {
                    "status": "completed", "pose_geometry": {"poses_valid": 1},
                    "cuda_execution": {"device_ordinal": 0, "ptx_sha256": "hash"},
                    "effort": {"total_evaluations": 9},
                    "configuration": {"config_sha256": tid, "backend": "cuda", "seed": case["seed"]},
                })
            accounting = dict(completed=2, failed=0, cancelled=0,
                              pipeline_drained=True, credits_released=True)
            def emit(task_rows):
                scaling.write_json(root / "batch_manifest.json",
                                   {"accounting": accounting, "tasks": task_rows})
            emit(rows)
            with self.assertRaisesRegex(ValueError, "did no completed work"):
                scaling.audit(root, planned, 2, "hash")
            sig, loads = scaling.audit(root, planned, 1, "hash")
            self.assertEqual(loads, [2])
            self.assertEqual(len(sig), 2)
            for invalid in [[rows[0], rows[0]], [rows[0]]]:
                emit(invalid)
                with self.assertRaisesRegex(ValueError, "task results"):
                    scaling.audit(root, planned, 1, "hash")

    def test_efficiency_uses_the_single_gpu_baseline_for_each_mode(self):
        trials = [dict(mode=m, schedule=s, gpu_count=n, throughput=r)
                  for m, s, n, r in [
                      ("strong", "static", 1, 4), ("strong", "static", 1, 6),
                      ("strong", "dynamic", 2, 8), ("weak", "static", 1, 2),
                      ("weak", "static", 4, 6)]]
        summary = scaling.summarize(trials)
        self.assertEqual(summary[1]["efficiency"], 0.8)
        self.assertEqual(summary[3]["efficiency"], 0.75)

    def test_cpu_smoke_requires_explicit_binary_and_never_discovers_devices(self):
        import argparse
        args = argparse.Namespace(binary=None, cpu_threads=1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "explicit --binary"):
                scaling.cpu_smoke(args, Path(tmp), {})

    def test_cpu_audit_rejects_dropped_rows_and_tampered_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planned = scaling.cpu_tasks()[:1]
            output = root / "screen"
            output.mkdir()
            directory = output / "tasks" / planned[0]["task_id"]
            directory.mkdir(parents=True)
            artifacts = []
            for name in scaling.ARTIFACTS:
                artifact = directory / name
                artifact.write_text("pinned artifact", encoding="utf-8")
                artifacts.append(dict(path=name, sha256=scaling.digest(artifact)))
            scaling.write_json(directory / "manifest.json", {
                "status": "completed", "configuration": {"backend": "cpu", "seed": planned[0]["seed"]},
                "cuda_execution": None, "effort": {"total_evaluations": 1}, "artifacts": artifacts,
            })
            row = dict(task_id=planned[0]["task_id"], seed=planned[0]["seed"], status="completed",
                       total_evaluations=1, modes_written=1, total_ms=1.0)
            accounting = dict(tasks_total=1, completed=1, failed=0, cancelled=0,
                              pipeline_drained=True, credits_released=True)
            batch = dict(configuration=dict(backend="cpu", devices=0), accounting=accounting, tasks=[row])
            scaling.write_json(output / "batch_manifest.json", batch)
            result, _, _ = scaling.audit_cpu(output, planned)
            self.assertEqual(result["accounting"]["completed"], 1)
            batch["tasks"] = []
            scaling.write_json(output / "batch_manifest.json", batch)
            with self.assertRaisesRegex(ValueError, "accounting incomplete|terminal task"):
                scaling.audit_cpu(output, planned)
            batch["tasks"] = [row]
            scaling.write_json(output / "batch_manifest.json", batch)
            (directory / scaling.ARTIFACTS[0]).write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact|manifest"):
                scaling.audit_cpu(output, planned)
