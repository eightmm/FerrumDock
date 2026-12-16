"""Regression guards for the 1mtv/44 counted replay diagnosis."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

_script = (Path(__file__).resolve().parents[1] / "results"
           / "steric_replay_cuda_2026-12-16" / "verify.py")
_spec = importlib.util.spec_from_file_location("replay_1mtv", _script)
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)


def interval(chain, **changes):
    sample = dict.fromkeys(replay.FIELDS, 0)
    sample.update(version=1, chain=chain, seed=44, steps=32, initialized=1,
                  rng_inc=f"{2*chain+1:016x}", rng_state="f" * 16, exhausted=1,
                  pose_energy_sha256="a" * 64, attempted=15, proposal_index=15,
                  accepted=14, rejected_mc=1, evaluations=2048, truncated_local=16)
    sample.update(changes)
    return "FD_RESIDENT_MC_WORK\t" + json.dumps(sample)


class WorkReplay(unittest.TestCase):
    def setUp(self):
        self.effort = dict(total_evaluations=32768, mc_proposals_completed=240,
                           failed_local_solves=0, truncated_local_solves=256,
                           converged_local_solves=0, total_local_solves=256,
                           energy_only_evaluations=0, feasible_candidates_observed=256)
        self.rows = [interval(i) for i in range(16)]

    def test_equal_pose_does_not_hide_initialization_or_proposal_drift(self):
        read = replay.read_trace
        original = read(self.rows, self.effort)
        self.assertIsNone(replay.first_difference(original, read(self.rows, self.effort)))
        self.rows[1] = interval(1, failed_local=1)
        extra = dict(self.effort, failed_local_solves=1, total_local_solves=257)
        changed = read(self.rows, extra)
        self.assertEqual(replay.first_difference(original, changed),
                         dict(round=0, chain=1, changes={"failed_local": [0, 1]}))
        self.assertEqual(replay.initial_failures(changed[1]), 1)
        self.rows[1] = interval(1, failed_local=1, attempted=16, proposal_index=16)
        failed_trial = read(self.rows, dict(extra, mc_proposals_completed=241))
        self.assertEqual(replay.initial_failures(failed_trial[1]), 0)

    def test_triplet_and_arms(self):
        saved = replay.check_archive()
        self.assertEqual(saved["first_difference"]["chain"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            arms = [Path(tmp) / arm for arm in ("lattice", "projected")]
            for root in arms:
                root.mkdir()
                run = saved[root.name]
                rows = _script.with_name(root.name + ".jsonl").read_text().splitlines()
                trace = "".join("FD_RESIDENT_MC_WORK\t" + row + "\n" for row in rows)
                for lane in ("control", "first", "second"):
                    (root / (lane + ".stderr")).write_text("" if lane == "control" else trace)
                    base = root / lane
                    base.mkdir()
                    artifacts = []
                    for name in run["artifacts"]:
                        data = name.encode()
                        if name == "scores.tsv":
                            data = (b"rank\tcandidate_id\tchain_id\tproposal_index\treported_score\n"
                                    b"1\t61\t8\t12\t-9.161\n2\t58\t5\t15\t-6.903\n")
                        (base / name).write_bytes(data)
                        artifacts.append(dict(name=name, bytes=len(data),
                                              sha256=hashlib.sha256(data).hexdigest()))
                    receipt = dict(status="completed", exit_code=0, configuration=run["settings"],
                                   build=dict(executable_sha256=run["executable"]),
                                   inputs={k: dict(fdmol_sha256=v) for k, v in replay.INPUTS.items()},
                                   cuda_execution=run["device"], box=run["box"], effort=run["effort"],
                                   objective=run["objective"], artifacts=artifacts)
                    (base / "manifest.json").write_text(json.dumps(receipt))
            self.assertEqual(replay.compare(*arms)["first_difference"], saved["first_difference"])
            with self.assertRaisesRegex(ValueError, "identity reused"):
                replay.compare(arms[0], arms[0])
            with self.assertRaisesRegex(ValueError, "wrong projection"):
                replay.compare(*reversed(arms))
            control = arms[0] / "control.stderr"
            control.write_text(trace)
            with self.assertRaisesRegex(ValueError, "control was traced"):
                replay.compare(*arms)
            control.write_text("")
            # Two internally valid receipts can disagree only in a lower-ranked pose.
            base = arms[1] / "second"
            scores = base / "scores.tsv"
            data = scores.read_bytes().replace(b"-6.903", b"-6.901")
            scores.write_bytes(data)
            receipt = json.loads((base / "manifest.json").read_bytes())
            entry = next(a for a in receipt["artifacts"] if a["name"] == scores.name)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            (base / "manifest.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "control vs second.*scores.tsv.*rank 2.*reported_score"):
                replay.compare(*arms)
            (arms[1] / "first" / "poses.sdf").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                replay.compare(*arms)

    def test_fail_closed_on_partial_or_inconsistent_records(self):
        read = replay.read_trace
        for text in ('{"n":1,"n":2}', '{"n":1e999}', '{"n":NaN}'):
            with self.assertRaises(ValueError):
                replay.parse_record(text)
        for bad in (self.rows[:-1], [], self.rows * 2, self.rows[::-1]):
            with self.assertRaises(ValueError):
                read(bad, self.effort)
        with self.assertRaisesRegex(ValueError, "extra interval after exhaustion"):
            read(self.rows + [interval(i, round=1) for i in range(16)], self.effort)
        with self.assertRaisesRegex(ValueError, "feasible candidate count"):
            read([interval(0, infeasible=1), *self.rows[1:]], self.effort)
        for fields in (dict(seed=45), dict(rng_inc="00"), dict(exhausted=False),
                       dict(remaining=1), dict(accepted=13), dict(evaluations=2047),
                       dict(truncated_local=17), dict(pose_energy_sha256="bad")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                read([interval(0, **fields), *self.rows[1:]], self.effort)
        with self.assertRaises(ValueError):
            read(self.rows, dict(self.effort, total_local_solves=257))
