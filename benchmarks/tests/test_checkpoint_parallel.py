import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "panel_v1" / "run_checkpoint_parallel.py"
spec = importlib.util.spec_from_file_location("checkpoint_parallel", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ParallelOutputs(unittest.TestCase):
    def write_shards(self, path, truncate=False, mismatch=False):
        shards = []
        for i, name in enumerate(["b", "a"]):
            output = path / name
            records = [dict(record="protocol", complexes=[name], schema="fd-search-policy-cpu-checkpoint-v1",
                            arms=list(runner.ARMS), expected_runs=1, budget_mode="evaluations",
                            seeds=[42 + int(mismatch and i == 1)]), dict(record="run", complex=name)]
            if i == 0 or not truncate:
                records.append(dict(record="completion", completed=True))
            output.write_text("".join(json.dumps(row) + "\n" for row in records))
            shards.append((name, output))
        return shards

    def test_request_order_and_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "panel.jsonl"
            runner.merge_outputs(self.write_shards(root), dest, 2)
            rows = [json.loads(line) for line in dest.read_text().splitlines()]
            self.assertEqual(rows[0]["expected_runs"], 2)
            self.assertEqual(rows[0]["complexes"], ["b", "a"])
            self.assertEqual([r["complex"] for r in rows[1:-1]], ["b", "a"])
            self.assertTrue(rows[-1]["completed"])

    def test_failure_never_publishes_partial_results(self):
        for corrupt in ("truncate", "mismatch"):
            with self.subTest(corrupt=corrupt), TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "panel.jsonl"
                shards = self.write_shards(root, **{corrupt: True})
                with self.assertRaises(ValueError):
                    runner.merge_outputs(shards, dest, 2)
                self.assertFalse(dest.exists())

    def test_competing_publish_preserves_original(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "panel.jsonl"
            dest.write_text("existing")
            with self.assertRaises(FileExistsError):
                runner.merge_outputs(self.write_shards(root), dest, 2)
            self.assertEqual(dest.read_text(), "existing")
