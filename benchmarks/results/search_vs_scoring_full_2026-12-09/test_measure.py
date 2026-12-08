"""Check retained-pose identity, native scores, collision handling and shard boundaries."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import measure


class PoseReceiptTests(unittest.TestCase):
    def setUp(self):
        self.case = measure.cmp.load_case(measure.prior.BENCH.parent / "fixtures/pdb_complexes/3ptb")
        self.atoms = self.case[2]

    def test_hydrogen_only_change_separates_observed_hashes(self):
        h = next(i for i, (label, _) in self.atoms.items() if label[1] == "HD")
        changed = self.atoms.copy()
        label, (x, y, z) = changed[h]
        changed[h] = (label, (x + 1, y, z))
        before = measure.pose_metrics([(self.atoms, -3.0)], self.case)
        after = measure.pose_metrics([(changed, -3.0)], self.case)
        self.assertEqual(before["observed_coordinate_payload_sha256"], after["observed_coordinate_payload_sha256"])
        self.assertNotEqual(before["full_atom_payload_sha256"], after["full_atom_payload_sha256"])
        self.assertGreater(before["retained_hydrogen_count"], 0)
        del changed[h]
        with self.assertRaisesRegex(ValueError, "retained_serials_differ"):
            measure.pose_metrics([(changed, -3.0)], self.case)

    def test_refuses_conflicting_private_pose_without_replacing_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses/t.pdbqt"
            measure.publish(path, b"first")
            measure.publish(path, b"first")
            with self.assertRaisesRegex(ValueError, "conflicting_existing_artifact"):
                measure.publish(path, b"other")
            self.assertEqual(path.read_bytes(), b"first")

    def test_replay_probe_scores_all_missed_ranks_and_only_rank_one_on_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(private_root=root, target="3ptb", engine="vina", ferrumdock="unused")
            key = dict(target=args.target, engine=args.engine, preset="high", seed=42)
            pdbqt = self.case[0]["ligand"].read_text()
            for shift, count in ((0., 1), (5., 2)):
                tagged = []
                for line in pdbqt.splitlines():
                    if line.startswith(("ATOM  ", "HETATM")):
                        line = line[:30] + f"{float(line[30:38]) + shift:8.3f}" + line[38:]
                    tagged.append(line)
                rank = "\n".join(tagged)
                content = "".join(f"MODEL {i}\n{rank}\nENDMDL\n" for i in (1, 2))
                pose = measure.pose_path(args, 42)
                pose.parent.mkdir(parents=True, exist_ok=True)
                pose.write_text(content)
                dock = dict(**key, status="success", pose_file_sha256=measure.cmp.digest(pose),
                            **measure.pose_metrics(measure.cmp.parse_poses(pose), self.case))
                receipt = measure.receipt_path(args, "dock", 42)
                receipt.parent.mkdir(parents=True, exist_ok=True)
                receipt.write_text(json.dumps(dock))
                row = key.copy()
                with patch.object(measure.prior, "measure", return_value={"test": True}) as local:
                    measure.probe(args, self.case, {}, row, root)
                self.assertEqual(local.call_count, count)
                self.assertEqual(row["status"], "measured")
            pose.write_text(content + "REMARK changed\n")
            with self.assertRaisesRegex(ValueError, "retained_pose_digest_mismatch"):
                measure.probe(args, self.case, {}, key.copy(), root)

    def test_fd_manifest_checks_high_effort_with_cpu_threads_only_on_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "scores.tsv").write_text("rank\treported_score\n1\t-3.121490\n")
            for engine in ("fd-cpu", "fd-cuda"):
                original = measure.archive_rows("3ptb", engine)[42]
                manifest = dict(configuration=original["configuration"], effort=original["effort"])
                (directory / "manifest.json").write_text(json.dumps(manifest))
                native, evidence = measure.fd_native(directory, engine, 42, [(self.atoms, -3.121)])
                self.assertEqual(native, [-3.121490])
                self.assertEqual(evidence["configuration"]["exhaustiveness"], 16)


if __name__ == "__main__":
    unittest.main()
