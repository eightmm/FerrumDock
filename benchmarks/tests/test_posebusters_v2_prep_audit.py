"""Synthetic-metadata tests for the PoseBusters v2 stage-diagnostics audit."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

PATH = (Path(__file__).resolve().parents[1] / "posebusters_v2"
        / "audit_preparation.py")
spec = importlib.util.spec_from_file_location("audit_preparation", PATH)
MOD = importlib.util.module_from_spec(spec)
sys.modules["audit_preparation"] = MOD
spec.loader.exec_module(MOD)

IDS = ["1ABC_LIG", "2ABC_LIG", "3ABC_LIG", "4ABC_LIG", "5ABC_LIG"]
OK = {"status": "pass"}


def bad(status, reason):
    return {"status": status, "reason": reason}


def het(groups=1, inside=0, outside=1, unknown=0):
    return {"groups": groups, "in_shell": inside, "outside_shell": outside,
            "unknown_box": unknown}


def row(tid, **over):
    base = {"target_id": tid, "identity": OK, "ligand": OK, "receptor": OK,
            "joined_status": "prepared", "joined_stage": None,
            "hetero": {"HEM": het(2, 1, 1, 0)}}
    base.update(over)
    return base


class TestStageAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "source.json"
        self.manifest = {"targets": [{"target_id": t} for t in IDS]}
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        pf = {"joined_status": "prep_failed", "joined_stage": "ligand"}
        self.diag = {
            "schema": MOD.SCHEMA, "count": 5,
            "source_manifest_sha256": MOD.sha256_file(self.path),
            "joint_prep_manifest_sha256": "a" * 64, "binary_sha256": "b" * 64,
            "upstream_summary": {"ignored": True},
            "targets": [
                row(IDS[0]),
                row(IDS[1], ligand=bad("fail", "kekulize"), **pf),
                row(IDS[2], receptor=bad("timeout", "altloc"), **pf),
                row(IDS[3], ligand=bad("fail", "kekulize"),
                    receptor=bad("blocked", "altloc"), **pf),
                row(IDS[4], identity={"status": "fail", "reasons": {
                    "source_parse": "bad record", "empty": True}},
                    joined_status="missing_source", hetero={}),
            ]}

    def report(self, **kw):
        return MOD.build_report(self.diag, self.manifest, self.path, **kw)

    def test_multi_blocker_aggregation(self):
        rep = self.report()
        c = rep["counts"]
        self.assertEqual((c["targets"], c["stages_clear"]), (5, 1))
        self.assertEqual(c["blocked_by_stage"],
                         {"identity": 1, "ligand": 2, "receptor": 2})
        self.assertEqual(c["stage_status"]["receptor"],
                         {"blocked": 1, "pass": 3, "timeout": 1})
        self.assertEqual(c["exact_blocker_sets"]["none"], 1)
        self.assertEqual(c["exact_blocker_sets"]["ligand+receptor"], 1)
        self.assertEqual(c["exact_blocker_sets"]["ligand"], 1)
        self.assertEqual(c["exact_blocker_sets"]["identity+ligand+receptor"], 0)
        self.assertEqual(rep["independent_primary_blockers"],
                         {"identity": 1, "ligand": 1, "receptor": 1})
        self.assertEqual(rep["tentative_upper_bounds"]["if_cleared"],
                         {"identity": 2, "ligand": 2, "receptor": 2})
        self.assertEqual(rep["reasons"]["ligand"], {"kekulize": 2})
        self.assertEqual(rep["reasons"]["identity"],
                         {"empty": 1, "source_parse: bad record": 1})
        self.assertEqual(rep["first_blocker_reasons"]["ligand: kekulize"], 2)
        self.assertEqual(c["joined_status"],
                         {"missing_source": 1, "prep_failed": 3, "prepared": 1})
        self.assertEqual(c["joined_stage"], {"ligand": 3})
        self.assertEqual(c["joint_vs_stages"],
                         {"stages_blocked/joined_missing_source": 1,
                          "stages_blocked/joined_prep_failed": 3,
                          "stages_clear/joined_prepared": 1})
        self.assertEqual(len(rep["targets"]), 5)
        self.assertEqual(rep["hetero_totals"]["groups"], 8)
        self.assertEqual(rep["hetero_by_code"]["HEM"]["targets"], 4)
        self.assertIn("not chemistry admission", rep["note"])

    def test_deterministic_and_input_order_independent(self):
        first = json.dumps(self.report(), sort_keys=True)
        self.diag["targets"].reverse()
        self.assertEqual(first, json.dumps(self.report(), sort_keys=True))

    def test_absent_rows_are_not_admitted(self):
        del self.diag["targets"][2]
        with self.assertRaisesRegex(ValueError, "absent=.*3ABC_LIG"):
            self.report()
        self.diag["targets"] = []
        with self.assertRaisesRegex(ValueError, "absent"):
            self.report()

    def test_duplicate_and_unknown_rows_rejected(self):
        self.diag["targets"].append(copy.deepcopy(self.diag["targets"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate=.*1ABC_LIG"):
            self.report()
        self.diag["targets"].pop()
        self.diag["targets"].append(row("9ZZZ_LIG"))
        with self.assertRaisesRegex(ValueError, "unknown=.*9ZZZ_LIG"):
            self.report()

    def test_pins_verified(self):
        self.diag["source_manifest_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "source manifest digest"):
            self.report()
        self.diag["source_manifest_sha256"] = MOD.sha256_file(self.path)
        with self.assertRaisesRegex(ValueError, "binary_sha256"):
            self.report(expected={"binary_sha256": "d" * 64})
        self.diag["joint_prep_manifest_sha256"] = "short"
        with self.assertRaisesRegex(ValueError, "malformed"):
            self.report()

    def test_count_mismatch_rejected(self):
        self.diag["count"] = 4
        with self.assertRaisesRegex(ValueError, "count"):
            self.report()

    def test_invalid_stage_joined_and_hetero_rejected(self):
        t = self.diag["targets"][0]
        t["ligand"] = {"status": "maybe"}
        with self.assertRaisesRegex(ValueError, "invalid ligand"):
            self.report()
        t["ligand"] = OK
        t["joined_status"] = "admitted"
        with self.assertRaisesRegex(ValueError, "joined_status"):
            self.report()
        t["joined_status"] = "prepared"
        t["hetero"] = {"HEM": het(1, 1, 1, 0)}
        with self.assertRaisesRegex(ValueError, "exceed groups"):
            self.report()
        t["hetero"] = {"HEM": {"groups": -1, "in_shell": 0,
                               "outside_shell": 0, "unknown_box": 0}}
        with self.assertRaisesRegex(ValueError, "invalid hetero groups"):
            self.report()
        del t["hetero"]
        with self.assertRaisesRegex(ValueError, "hetero"):
            self.report()


if __name__ == "__main__":
    unittest.main()
