"""Synthetic-metadata tests for the PoseBusters v2 stage-diagnostics audit."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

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


class TestStageAuditMalformedAndControls(unittest.TestCase):
    """Synthetic malformed inputs and legitimate #264-shaped controls."""

    setUp = TestStageAudit.setUp
    report = TestStageAudit.report

    def write_manifest(self, manifest):
        self.manifest = manifest
        self.path.write_text(json.dumps(manifest), encoding="utf-8")
        self.diag["source_manifest_sha256"] = MOD.sha256_file(self.path)

    def full_manifest(self, missing=(IDS[4],)):
        rows = [{"target_id": t, "source_status":
                 "missing_source" if t in missing else "indexed"} for t in IDS]
        return {"schema": MOD.SOURCE_SCHEMA, "roster": {"count": len(IDS)},
                "summary": {"planned": len(IDS),
                            "indexed": len(IDS) - len(missing)},
                "targets": rows}

    def test_identical_labels_counted_once_distinct_kept(self):
        t = self.diag["targets"][1]
        t["ligand"] = {"status": "fail", "reason": "kekulize",
                       "reasons": ["kekulize", "valence", "valence"]}
        rep = self.report()
        self.assertEqual(rep["reasons"]["ligand"], {"kekulize": 2, "valence": 1})
        self.assertEqual(rep["first_blocker_reasons"],
                         {"identity: empty": 1,
                          "identity: source_parse: bad record": 1,
                          "ligand: kekulize": 2, "ligand: valence": 1,
                          "receptor: altloc": 1})
        detail = rep["targets"][1]["stages"]["ligand"]
        self.assertEqual(detail["reasons"], ["kekulize", "valence"])

    def test_malformed_reason_labels_rejected(self):
        t = self.diag["targets"][1]
        for reasons in (["kekulize", ""], ["kekulize", 3], [None],
                        {"flag": False}, {"flag": 1}, {"flag": None},
                        {"flag": ""}, {"flag": ["x"]}, {"": True}):
            t["ligand"] = {"status": "fail", "reasons": reasons}
            with self.subTest(reasons=reasons), \
                    self.assertRaisesRegex(ValueError, "2ABC_LIG: ligand reasons"):
                self.report()

    def test_pass_with_failure_labels_rejected(self):
        t = self.diag["targets"][0]
        for cell in ({"status": "pass", "reason": "kekulize"},
                     {"status": "pass", "reasons": ["kekulize"]},
                     {"status": "pass", "reasons": {"flag": True}}):
            t["ligand"] = cell
            with self.subTest(cell=cell), \
                    self.assertRaisesRegex(ValueError, "pass carries failure"):
                self.report()
        t["ligand"] = {"status": "pass", "reason": None, "reasons": []}
        self.assertEqual(self.report()["counts"]["stages_clear"], 1)

    def test_empty_target_ids_rejected(self):
        self.diag["targets"][0]["target_id"] = ""
        with self.assertRaisesRegex(ValueError, "diagnostics target_id"):
            self.report()
        self.diag["targets"][0]["target_id"] = IDS[0]
        self.write_manifest({"targets": [{"target_id": t} for t in IDS[:4]]
                             + [{"target_id": ""}]})
        with self.assertRaisesRegex(ValueError, "source manifest target_id"):
            self.report()
        self.write_manifest({"targets": [{"target_id": t} for t in IDS[:4]]
                             + [{"pdb_id": "5ABC"}]})
        with self.assertRaisesRegex(ValueError, "source manifest target_id"):
            self.report()

    def test_count_requires_strict_int(self):
        for count in (True, 5.0, "5", None):
            self.diag["count"] = count
            with self.subTest(count=count), \
                    self.assertRaisesRegex(ValueError, "count"):
                self.report()
        self.diag["targets"] = self.diag["targets"][:1]
        self.write_manifest({"targets": [{"target_id": IDS[0]}]})
        self.diag["count"] = True
        with self.assertRaisesRegex(ValueError, "count"):
            self.report()
        self.diag["count"] = 1
        self.assertEqual(self.report()["counts"]["targets"], 1)

    def test_pins_require_strings(self):
        digest = self.diag["binary_sha256"]
        for value in (int("1" * 64), True, 0, None):
            self.diag["binary_sha256"] = value
            with self.subTest(value=value), \
                    self.assertRaisesRegex(ValueError, "malformed binary_sha256"):
                self.report()
        self.diag["binary_sha256"] = digest
        with self.assertRaisesRegex(ValueError, "malformed expected binary"):
            self.report(expected={"binary_sha256": int("1" * 64)})
        with self.assertRaisesRegex(ValueError, "unknown expected"):
            self.report(expected={"other_sha256": "b" * 64})
        with self.assertRaisesRegex(ValueError, "joint_prep_manifest_sha256"):
            self.report(expected={"joint_prep_manifest_sha256": "e" * 64,
                                  "binary_sha256": digest})
        rep = self.report(expected={"binary_sha256": digest,
                                    "joint_prep_manifest_sha256": None})
        self.assertEqual(rep["pins"]["binary_sha256"], digest)

    def test_source_bytes_bound_to_parsed_manifest(self):
        stale = copy.deepcopy(self.manifest)
        stale["targets"].append({"target_id": "6ABC_LIG"})
        with self.assertRaisesRegex(ValueError, "contents do not match"):
            MOD.build_report(self.diag, stale, self.path)
        retyped = {"targets": [{"target_id": t, "flag": 1} for t in IDS]}
        self.write_manifest({"targets": [{"target_id": t, "flag": True}
                                         for t in IDS]})
        with self.assertRaisesRegex(ValueError, "contents do not match"):
            MOD.build_report(self.diag, retyped, self.path)
        raw = ('{"targets": [], "targets": %s}'
               % json.dumps(self.manifest["targets"])).encode()
        self.path.write_bytes(raw)
        self.diag["source_manifest_sha256"] = MOD.sha256_file(self.path)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.report()
        self.write_manifest({"targets": [{"target_id": t} for t in IDS]})
        digest, parsed = MOD.load_source(self.path)
        self.assertEqual((digest, parsed),
                         (MOD.sha256_file(self.path), self.manifest))

    def test_hetero_partition_and_codes(self):
        t = self.diag["targets"][0]
        t["hetero"] = {"HEM": het(3, 1, 1, 0)}
        with self.assertRaisesRegex(ValueError, "do not partition groups"):
            self.report()
        t["hetero"] = {"HEM": het(0, 0, 0, 0)}
        with self.assertRaisesRegex(ValueError, "invalid hetero groups"):
            self.report()
        t["hetero"] = {"HEM": het(True, 1, 0, 0)}
        with self.assertRaisesRegex(ValueError, "invalid hetero groups"):
            self.report()
        t["hetero"] = {"": het()}
        with self.assertRaisesRegex(ValueError, "invalid hetero entry"):
            self.report()
        t["hetero"] = {"HEM": het(3, 1, 1, 1), "ZN": het(1, 0, 0, 1)}
        rep = self.report()
        self.assertEqual(rep["hetero_by_code"]["ZN"]["unknown_box"], 1)
        t["hetero"] = {}
        self.assertEqual(self.report()["targets"][0]["hetero_totals"]["groups"], 0)

    def test_prepared_with_failure_stage_rejected(self):
        self.diag["targets"][0]["joined_stage"] = "ligand"
        with self.assertRaisesRegex(ValueError, "prepared joined_status has"):
            self.report()

    def test_independent_stages_may_disagree_with_joined(self):
        ts = self.diag["targets"]
        ts[0].update(joined_status="prep_failed", joined_stage=None)
        ts[1].update(ligand=OK, joined_status="prep_failed",
                     joined_stage="receptor_merge")
        ts[2].update(joined_status="prepared", joined_stage=None)
        ts[4].update(identity=OK, receptor=bad("fail", "altloc"))
        rep = self.report()
        c = rep["counts"]
        self.assertEqual(c["joint_vs_stages"],
                         {"stages_blocked/joined_missing_source": 1,
                          "stages_blocked/joined_prep_failed": 1,
                          "stages_blocked/joined_prepared": 1,
                          "stages_clear/joined_prep_failed": 2})
        self.assertEqual(c["joined_stage"],
                         {"ligand": 1, "receptor_merge": 1})
        self.assertEqual(c["stage_status"]["identity"], {"pass": 5})

    def test_full_source_manifest_accepted(self):
        self.write_manifest(self.full_manifest())
        rep = self.report()
        self.assertEqual(rep["counts"]["joined_status"]["missing_source"], 1)

    def test_minimal_target_only_manifest_accepted(self):
        self.write_manifest({"targets": [{"target_id": t} for t in IDS]})
        self.diag["targets"][0]["joined_status"] = "missing_source"
        self.assertEqual(self.report()["counts"]["targets"], 5)

    def test_present_source_fields_validated(self):
        cases = []
        m = self.full_manifest()
        m["schema"] = "other"
        cases.append((m, "schema"))
        m = self.full_manifest()
        m["targets"][0]["source_status"] = "absent"
        cases.append((m, "invalid source_status"))
        for section, key, value in (("roster", "count", 4),
                                    ("roster", "count", True),
                                    ("summary", "planned", 5.0),
                                    ("summary", "indexed", 5)):
            m = self.full_manifest()
            m[section][key] = value
            cases.append((m, f"{section}.{key}"))
        m = self.full_manifest()
        m["summary"] = []
        cases.append((m, "summary must be an object"))
        for manifest, pattern in cases:
            self.write_manifest(manifest)
            with self.subTest(pattern=pattern), \
                    self.assertRaisesRegex(ValueError, pattern):
                self.report()

    def test_source_status_without_summary_or_roster_accepted(self):
        m = self.full_manifest()
        del m["summary"], m["roster"], m["schema"]
        self.write_manifest(m)
        self.assertEqual(self.report()["counts"]["targets"], 5)
        self.diag["targets"][4]["joined_status"] = "prep_failed"
        with self.assertRaisesRegex(ValueError, "5ABC_LIG: source_status"):
            self.report()

    def test_empty_manifest_and_diagnostics_accepted(self):
        self.write_manifest({"targets": []})
        self.diag.update(targets=[], count=0)
        rep = self.report()
        self.assertEqual((rep["counts"]["targets"], rep["targets"]), (0, []))

    def test_partial_source_status_skips_indexed_tally(self):
        m = self.full_manifest()
        del m["targets"][0]["source_status"]
        m["summary"]["indexed"] = 0
        self.write_manifest(m)
        self.assertEqual(self.report()["counts"]["targets"], 5)

    def test_source_missing_vs_joined_checked_when_supplied(self):
        self.write_manifest(self.full_manifest())
        self.diag["targets"][4]["joined_status"] = "prep_failed"
        with self.assertRaisesRegex(ValueError, "5ABC_LIG: source_status"):
            self.report()
        self.diag["targets"][4]["joined_status"] = "missing_source"
        self.diag["targets"][0]["joined_status"] = "missing_source"
        with self.assertRaisesRegex(ValueError, "1ABC_LIG: source_status"):
            self.report()
        m = self.full_manifest()
        del m["targets"][0]["source_status"]
        del m["summary"]["indexed"]
        self.write_manifest(m)
        self.assertEqual(
            self.report()["counts"]["joined_status"]["missing_source"], 2)

    def test_main_out_is_exclusive(self):
        diag_path = Path(self.tmp.name) / "diag.json"
        diag_path.write_text(json.dumps(self.diag), encoding="utf-8")
        out = Path(self.tmp.name) / "report.json"
        argv = ["audit_preparation.py", "--diagnostics", str(diag_path),
                "--source-manifest", str(self.path), "--out", str(out),
                "--binary-sha256", "b" * 64]
        with mock.patch.object(sys, "argv", argv):
            MOD.main()
        text = out.read_text(encoding="utf-8")
        self.assertEqual(json.loads(text), json.loads(json.dumps(
            self.report(expected={"binary_sha256": "b" * 64}))))
        with mock.patch.object(sys, "argv", argv), \
                self.assertRaises(FileExistsError):
            MOD.main()
        self.assertEqual(out.read_text(encoding="utf-8"), text)


if __name__ == "__main__":
    unittest.main()
