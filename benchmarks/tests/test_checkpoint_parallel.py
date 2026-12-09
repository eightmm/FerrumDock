import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "panel_v1" / "run_checkpoint_parallel.py"
spec = importlib.util.spec_from_file_location("checkpoint_parallel", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def rows(target):
    seed, cap = 42, 4096
    result = [
        dict(record="protocol", complexes=[target], schema="fd-search-policy-cpu-checkpoint-v1",
             arms=list(runner.ARMS), expected_runs=4, budget_mode="evaluations",
             seeds=[seed], evaluation_caps=[cap], repeats=1),
        dict(record="fixture", complex=target),
        dict(record="cohort", complex=target, seed=seed),
    ]
    for arm in runner.ARMS:
        identity = f"{target}-{seed}-{cap}-0-{arm}"
        result.append(dict(record="run", complex=target, seed=seed, evaluation_cap=cap, repeat=0,
                           strategy=arm, run_id=identity, common_output={"returned_count": 1},
                           native_output={"returned_count": 0}))
        result.append(dict(record="candidate", run_id=identity, selection="common",
                           candidate={"rank": 1, "atom_coords_angstrom": [[1.625, 0.0, -0.0]]}))
    result.append(dict(record="completion", completed=True))
    return result


class ParallelOutputs(unittest.TestCase):
    def write_shards(self, root, second=None):
        shards = []
        for target in ("b", "a"):
            result = rows(target)
            if target == "a" and second:
                second(result)
            path = root / target
            path.write_text("".join(json.dumps(row) + "\n" for row in result))
            shards.append((target, path))
        return shards

    def test_request_order_and_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "panel.jsonl"
            shards = self.write_shards(root)
            runner.merge_outputs(shards, dest, 2)
            merged = dest.read_bytes().splitlines()
            self.assertEqual(json.loads(merged[0])["expected_runs"], 8)
            self.assertEqual(json.loads(merged[0])["complexes"], ["b", "a"])
            self.assertEqual(merged[1:-1], [line for _, path in shards for line in path.read_bytes().splitlines()[1:-1]])
            self.assertTrue(json.loads(merged[-1])["completed"])

    def test_failure_never_publishes_partial_results(self):
        def replace_one_run(result):
            result[5:7] = result[3:5]

        corruptions = {
            "truncated": lambda result: result.pop(),
            "unexpected seeds": lambda result: result[0].update(seeds=[43]),
            "header count": lambda result: result[0].update(expected_runs=0),
            "missing fixture": lambda result: result.pop(1),
            "missing cohort": lambda result: result.pop(2),
            "duplicate run replaces a planned run": replace_one_run,
            "run identity": lambda result: result[3].update(run_id="wrong"),
            "missing candidate": lambda result: result.pop(4),
            "candidate rank": lambda result: result[4]["candidate"].update(rank=2),
            "foreign candidate": lambda result: result[4].update(run_id=rows("b")[3]["run_id"]),
            "extra candidate": lambda result: result.insert(5, result[4]),
        }
        for name, corrupt in corruptions.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "panel.jsonl"
                shards = self.write_shards(root, corrupt)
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
