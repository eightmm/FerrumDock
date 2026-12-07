"""Exercise native-bank JSONL semantics with synthetic records and real 3PTB geometry."""

import importlib.util
import json
import lzma
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


BENCHMARKS = Path(__file__).resolve().parents[1]
ARCHIVE = BENCHMARKS / "results/search_policy_cpu_2026-12-03/equal_evaluations.jsonl.xz"
METRIC = "direct-atom-order-rmsd"


def native_records():
    # Offset a preserved symmetric 3PTB pose inside its box. This puts direct
    # and graph RMSD on opposite sides of 2 Å without changing bond lengths.
    with lzma.open(ARCHIVE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["record"] == "fixture" and row["complex"] == "3ptb":
                fixture = row
            if (row["record"] == "candidate" and row["run_id"] == "3ptb-42-8192-0-csa-v1"
                    and row["selection"] == "native" and row["candidate"]["rank"] == 1):
                candidate = row["candidate"]
                break
        else:
            raise ValueError("archived 3ptb control pose missing")
    candidate["pose"]["translation_angstrom"][0] += 1.5
    for point in candidate["atom_coords_angstrom"]:
        point[0] += 1.5
    direct = candidate["direct_rmsd_angstrom"] = 2.2114182474920736
    graph = candidate["retained_graph_rmsd_angstrom"] = 1.565333460363469
    quality = dict(
        returned_count=1, top1_objective_kcal_mol=candidate["search_objective_kcal_mol"],
        top1_reported_vina_score_kcal_mol=candidate["reported_vina_score_kcal_mol"],
        top1_direct_rmsd_angstrom=direct, topk_best_direct_rmsd_angstrom=direct,
        top1_retained_graph_rmsd_angstrom=graph, topk_best_retained_graph_rmsd_angstrom=graph,
        top1_success_2a=False, topk_success_2a=False, top1_valid_success_2a=False,
        topk_valid_success_2a=False, geometry_valid_count=1, top1_geometry_valid=True,
    )
    member = {key: candidate[key] for key in (
        "candidate_id", "chain_id", "proposal_index", "pose", "search_objective_kcal_mol"
    )}
    member["feasible"] = True
    arm = "csa-native-cuda-v1"
    proto = dict(record="protocol", schema="fd-search-policy-native-csa-v1", arms=[arm],
                 success_metric=METRIC, expected_runs=2, source_revision="synthetic-test",
                 harness_source_sha256="0"*64, top_k=9, cluster_cutoff_angstrom=2)
    run = dict(record="run", complex="3ptb", strategy=arm, bank_rmsd_metric=METRIC, success_metric=METRIC)
    return [
        proto, fixture,
        dict(run, run_id="r1", status="ok", native_bank=[member], native_output=quality),
        dict(record="candidate", run_id="r1", selection="native_bank_top_k", candidate=candidate),
        dict(run, run_id="r2", status="search_error", error="synthetic dispatch failure"),
        dict(record="completion", completed=True),
    ]


@unittest.skipUnless(importlib.util.find_spec("numpy"), "coordinate audit requires numpy")
class NativeBankCoordinateAudit(unittest.TestCase):
    def audit(self, records):
        with TemporaryDirectory() as tmp:
            rows = Path(tmp) / "rows.jsonl"
            rows.write_text("".join(json.dumps(row) + "\n" for row in records))
            return subprocess.run([sys.executable, str(BENCHMARKS / "audit_search_policy_rmsd.py"), str(rows)],
                                  text=True, capture_output=True)

    def test_direct_threshold_and_failed_run_denominator(self):
        result = self.audit(native_records())
        self.assertEqual(result.returncode, 0, result.stderr)
        certificate = json.loads(result.stdout.split("AUDIT_PASS ")[1])
        self.assertEqual(certificate["run_status_counts"], {"ok": 1, "search_error": 1})
        self.assertEqual(certificate["candidates"], 1)
        self.assertEqual(certificate["selection_metrics"]["success_and_clustering"], "direct")

    def test_graph_success_cannot_substitute_for_direct(self):
        records = native_records()
        records[2]["native_output"]["top1_success_2a"] = True
        result = self.audit(records)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("top1_success_2a", result.stderr)

    def test_selected_pose_must_belong_to_final_bank(self):
        records = native_records()
        records[2]["native_bank"][0]["candidate_id"] += 1
        self.assertNotEqual(self.audit(records).returncode, 0)


if __name__ == "__main__":
    unittest.main()
