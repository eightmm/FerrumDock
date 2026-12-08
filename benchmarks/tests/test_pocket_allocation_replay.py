import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "pocket_allocation_replay.py"
SPEC = importlib.util.spec_from_file_location("pocket_replay", SCRIPT)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class PocketReplayTest(unittest.TestCase):
    def test_exported_pose_identity_and_crystal_serial_validation(self):
        content = (b"REMARK FERRUMDOCK POCKET_ID=primary START_ORDINAL=0 "
                   b"POCKET_CANDIDATE=primary/0/1\n"
                   b"ATOM      1  C   UNL     1       1.000   2.000   3.000\n")
        pose = dict(pocket_id="primary", start_ordinal=0, candidate_id="primary/0/1",
                    artifact=dict(path="pose.pdbqt", sha256=hashlib.sha256(content).hexdigest()))
        cases = [
            ([pose], {2: ()}, "missing crystal heavy-atom serials.*2"),
            ([pose, pose], {1: ()}, "duplicate exported pose identity"),
            ([dict(pose, start_ordinal=1)], {1: ()}, "PDBQT candidate identity disagrees"),
        ]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "pose.pdbqt").write_bytes(content)
            for poses, reference, reason in cases:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    replay.geometry(directory, {"poses": poses}, reference)

    def test_changed_shared_work_rejects_comparison_even_with_same_seed(self):
        key = ("primary", 0)
        prefix = {key: dict(seed=17, work={"direct_rank_evaluations": 0})}
        full = {key: dict(seed=17, work={"direct_rank_evaluations": 1})}
        with patch.object(replay, "load_run", side_effect=[({}, prefix, {}), ({}, full, {})]):
            with self.assertRaisesRegex(ValueError, "shared terminal receipts differ"):
                replay.replay(None, None, [])

    def test_ranking_axes_missing_geometry_and_failures(self):
        work = dict(reserved_joint_evaluations=8, initialization=dict(joint_evaluations=2),
                    proposals=dict(joint_evaluations=3), direct_rank_evaluations=1,
                    unresolved_evaluations=0, exact=True)
        one = dict(status="candidate", pocket_id="primary", start_ordinal=0,
                   common_score=-4, grid_search_objective=-2, grid_reported_score=-5,
                   work=work)
        two = dict(one, pocket_id="decoy_b", common_score=-6, grid_reported_score=-2)
        failed = dict(one, status="initialization_miss", start_ordinal=1,
                      work=dict(work, direct_rank_evaluations=0))
        result = replay.summarize([one, two, failed], {("primary", 0): 1.0})
        self.assertEqual(result["statuses"], {"candidate": 2, "initialization_miss": 1})
        self.assertEqual(result["reserved_search_evals"], 24)
        self.assertEqual(result["direct_rank_evals"], 2)
        self.assertEqual(result["common_direct"]["pocket"], "decoy_b")
        self.assertIsNone(result["common_direct"]["direct_rmsd_A"])
        self.assertEqual(result["grid_reported"]["direct_rmsd_A"], 1.0)
        self.assertEqual(result["either_run_exported_geometry_count"], 1)
        self.assertIsNone(replay.summarize([failed], {})["common_direct"])
