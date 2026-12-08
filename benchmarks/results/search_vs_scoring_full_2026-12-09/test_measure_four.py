"""Check the four-chain arm pins and retained evidence on a command failure."""

from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import measure_four as four


class FourChainTests(unittest.TestCase):
    def test_four_chain_archive_and_configuration_reject_sixteen(self):
        for engine in ("fd-cpu", "fd-cuda"):
            low = four.low_rows("3ptb", engine)
            high = four.full.archive_rows("3ptb", engine)
            self.assertEqual(set(low), set(four.full.SEEDS))
            for seed, original in low.items():
                self.assertEqual(original["preset"], "low")
                config = four.validate_config(original["configuration"], engine, seed)
                self.assertEqual(config["exhaustiveness"], 4)
                with self.assertRaisesRegex(ValueError, "fd_configuration_mismatch"):
                    four.validate_config(high[seed]["configuration"], engine, seed)

    def test_timeout_keeps_sanitized_argv_and_measured_wall_time(self):
        case = four.full.cmp.load_case(four.prior.BENCH.parent / "fixtures/pdb_complexes/3ptb")
        args = SimpleNamespace(engine="fd-cpu", ferrumdock=Path("/private/executable"))
        original = four.low_rows("3ptb", "fd-cpu")[42]
        row = four.full.new_dock(original) | dict(seed=42)
        policy = dict(binary_sha256="test", inputs=original["inputs"])
        def timeout(run, binary, case, scratch, limit):
            self.assertEqual((run["preset"], limit), ("low", 150))
            run.update(argv=[binary, "--ligand", str(case[0]["ligand_manifest"])], wall_seconds=limit)
            raise subprocess.TimeoutExpired("dock", limit)
        with tempfile.TemporaryDirectory() as tmp, patch.object(four.prior.run_stage1, "measure", timeout):
            with self.assertRaises(subprocess.TimeoutExpired):
                four.dock(args, case, policy, original, row, Path(tmp))
        self.assertEqual(row["argv"], ["fd-cpu", "--ligand", "ligand.fdmol"])
        self.assertEqual(row["wall_seconds"], 150)
        self.assertIsNone(row["pose_file_sha256"])

    def test_native_score_rank_and_header_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.tsv"
            path.write_text("rank\treported_score\n1\t-1.234499\n")
            self.assertEqual(four.native_scores(path, [({}, -1.234)]), [-1.234499])
            with self.assertRaisesRegex(ValueError, "fd_score_header_mismatch"):
                four.native_scores(path, [({}, -1.25)])


if __name__ == "__main__":
    unittest.main()
