import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "pocket_start_allocation_panel.py"


class PocketStartAllocationPanelTest(unittest.TestCase):
    def test_missing_run_outputs_remain_in_complete_seed_roster(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crystal = root / "crystal.json"
            crystal.write_text(json.dumps([{"serial": 1, "coords": [1, 2, 3]}]))
            crystal_sha = hashlib.sha256(crystal.read_bytes()).hexdigest()
            (root / "environment.json").write_text(json.dumps({
                "inputs": {"crystal_ligand_heavy.json": {"sha256": crystal_sha}},
            }))
            runs = {str(seed): {"equal": 1, "primary-weighted": 2} for seed in range(42, 62)}
            (root / "runs.json").write_text(json.dumps(runs))
            args = [sys.executable, SCRIPT, root, crystal]
            output = subprocess.run(args, capture_output=True, text=True, check=True)
            report = json.loads(output.stdout)
            self.assertEqual([pair["seed"] for pair in report["pairs"]], list(range(42, 62)))
            for pair in report["pairs"]:
                self.assertIsNone(pair["equal"]["top1"])
                self.assertEqual(pair["equal"]["exit_code"], 1)
                self.assertEqual(pair["primary-weighted"]["status"], "missing")
                self.assertEqual(pair["matched_terminal_receipts"], 0)
            del runs["45"]
            (root / "runs.json").write_text(json.dumps(runs))
            output = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertNotEqual(output.returncode, 0)
            self.assertIn("all 20 planned seeds", output.stderr)
