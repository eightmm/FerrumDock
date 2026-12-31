import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "empirical_scoring/pb2_effort_strata.py"
sys.path.insert(0, str(SCRIPT.parent))
try:
    import pb2_effort_strata as mod
finally:
    sys.path.pop(0)

DEFAULT_KEY = ("G0_deep_default", "T1_LOW_STRICT", 42)

# Five targets spanning <8 vs >=8 torsions, strict intersection, and unresolved:
# (target_id, torsions, identity_match, in_dev_strict, in_held_strict)
TARGETS = [
    ("T1_LOW_STRICT", 2, True, True, True),
    ("T2_HIGH_STRICT", 8, True, True, True),
    ("T3_LOW_DEV_ONLY", 7, True, True, False),
    ("T4_HIGH_LEAKED", 12, True, False, False),
    ("T5_UNRESOLVED", 9, False, False, False),
]
# Random-start (G0, G1) and torsion-bank (single-start G2, multi-attempt G3).
ARMS = [
    ("G0_deep_default", "random"),
    ("G1_deep_wide_core", "random"),
    ("G2_deep_s05_wide_core", "torsion-bank"),
    ("G3_deep_v2_promoted", "torsion-bank"),
]
SEEDS = [42, 43]


def _sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _write_json(path: Path, obj: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha(raw)


def _make_effort(
    *, requested: int, completed: int, steps: int, init_attempts: int, proposal_failures: int, total_evals: int
) -> dict[str, int]:
    proposals = steps * completed
    failed = init_attempts - completed + proposal_failures
    total_solves = proposals + init_attempts
    return {
        "chains_requested": requested,
        "chains_completed": completed,
        "mc_proposals_requested": steps * requested,
        "mc_proposals_completed": proposals,
        "total_evaluations": total_evals,
        "energy_only_evaluations": 0,
        "total_local_solves": total_solves,
        "converged_local_solves": 0,
        "truncated_local_solves": total_solves - failed,
        "failed_local_solves": failed,
        "feasible_candidates_observed": total_solves - failed,
        "num_modes_requested": 9,
        "num_modes_written": 9,
    }


def _arm_effort(arm: str, seed: int) -> tuple[int, int, int, int]:
    """Return (completed, init_attempts, proposal_failures, total_evaluations)."""
    if arm == "G0_deep_default":
        # 2 missing chains need >= 8 init failures; use 10.
        return 98, 108, 5, 250_000
    if arm == "G1_deep_wide_core":
        # No missing chain on seed 42, one on seed 43.
        return (100, 102, 3, 260_000) if seed == 42 else (99, 104, 3, 260_000)
    if arm == "G2_deep_s05_wide_core":
        # Single start per chain: 25 missing chains would fail decompose_effort.
        return 75, 100, 4, 190_000
    return 97, 111, 6, 255_000  # multi-attempt torsion-bank (G3)


def _hit_labels(tid: str, sampler: str, seed: int) -> tuple[int, bool]:
    """Deterministic (sym_first_hit, top1_pb_valid) covering top1, top9, and joint."""
    if tid == "T1_LOW_STRICT":  # top1 on both seeds, PB-invalid on seed 43
        return 1, seed == 42
    if tid == "T2_HIGH_STRICT":  # top3 on seed 42; torsion-bank top1 joint on seed 43
        if seed == 42:
            return 3, True
        return (1 if sampler == "torsion-bank" else 0), True
    if tid == "T3_LOW_DEV_ONLY":
        return 1, True
    if tid == "T4_HIGH_LEAKED":  # top9 only on seed 42
        return (9, True) if seed == 42 else (0, False)
    return 0, True  # unresolved


def _build_fixture(root: Path, *, shuffle_orders: bool = False) -> dict:
    """Create a self-contained PB2-308-style sealed rematch fixture."""
    rematch_dir = root / "rematch"
    data_root = root / "data_root"
    prep_path = root / "prepared_manifest.json"
    leak_path = root / "leakage_v2.json"

    prep_targets = [
        {
            "target_id": tid,
            "receptor_tier": "strict-275",
            "receptor_scope": "full",
            "receptor_fdmol": f"targets/{tid}/receptor.fdmol",
            "receptor_fdmol_sha256": _sha(f"rec-fdmol-{tid}"),
            "ligand_fdmol": f"targets/{tid}/ligand.fdmol",
            "ligand_fdmol_sha256": _sha(f"lig-fdmol-{tid}"),
            "ligand_sha256": _sha(f"lig-pdbqt-{tid}"),
            "ligand_identity_match": id_match,
            "charge_domain": None,
        }
        for tid, _, id_match, _, _ in TARGETS
    ]
    if shuffle_orders:
        prep_targets.reverse()
    blob = json.dumps(prep_targets, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prep_sha = _write_json(prep_path, {
        "schema_version": "pb2-308-prepared-manifest-v1",
        "roster_count": len(prep_targets),
        "identity_mismatch_targets": sorted(t["target_id"] for t in prep_targets if not t["ligand_identity_match"]),
        "targets_sha256": _sha(blob),
        "targets": prep_targets,
    })

    # Leakage audit v2 fixture (2 dev trains, 2 held_out trains).
    dev_strict = [t[0] for t in TARGETS if t[3]]
    held_strict = [t[0] for t in TARGETS if t[4]]
    both_strict = sorted(set(dev_strict) & set(held_strict))

    def section(label: str, trains: list[str], strict_ids: list[str]) -> dict:
        return {
            "comparison": label,
            "train_count": len(trains),
            "test_count": len(TARGETS),
            "pairs": [{"train_id": tr, "target_id": t[0]} for tr in trains for t in TARGETS],
            "clean_strict_count": len(strict_ids),
            "clean_strict_ids": strict_ids,
        }

    _write_json(leak_path, {
        "schema": "fd-leakage-audit-v2",
        "panel_v2_dev_count": 2,
        "panel_v2_held_out_count": 2,
        "pb2_count": len(TARGETS),
        "dev_vs_pb2": section("panel_v2_dev_vs_pb2", ["DEV_A", "DEV_B"], dev_strict),
        "held_out_vs_pb2": section("panel_v2_held_out_vs_pb2", ["HELD_A", "HELD_B"], held_strict),
        "pb2_strict_against_both": {"count": len(both_strict), "ids": both_strict},
    })

    # Per-(arm, target, seed) task manifests, receipt records, and evaluated rows.
    records, rows, arm_provenance = [], [], []
    for arm, sampler in ARMS:
        extra = {} if sampler == "random" else {"init_sampler": sampler}
        arm_provenance.append({"arm": arm, "configuration": {"backend": "cuda", "resident_mc": True, **extra}})

        for tid, torsions, id_match, _, _ in TARGETS:
            for seed in SEEDS:
                task_id = f"{tid}__s{seed}"
                rel_task_dir = f"results/{arm}/tasks/{task_id}"
                completed, init_attempts, proposal_failures, total_evals = _arm_effort(arm, seed)
                manifest_sha = _write_json(data_root / rel_task_dir / "manifest.json", {
                    "status": "completed",
                    "exit_code": 0,
                    "configuration": {
                        "seed": seed,
                        "backend": "cuda",
                        "search_execution": "resident-mc",
                        "search_strategy": "mc-chains@1",
                        "exhaustiveness": 100,
                        "mc_steps_per_chain": 30,
                        "local_max_evaluations": 128,
                        "num_modes": 9,
                        **extra,
                    },
                    "inputs": {
                        "ligand": {
                            "molecule_id": "ligand",
                            "fdmol_path": f"./targets/{tid}/ligand.fdmol",
                            "fdmol_sha256": _sha(f"lig-fdmol-{tid}"),
                            "pdbqt_sha256": _sha(f"lig-pdbqt-{tid}"),
                            "active_torsion_count": torsions,
                        },
                        "receptor": {
                            "molecule_id": "receptor",
                            "fdmol_path": f"./targets/{tid}/receptor.fdmol",
                            "fdmol_sha256": _sha(f"rec-fdmol-{tid}"),
                        },
                    },
                    "effort": _make_effort(
                        requested=100,
                        completed=completed,
                        steps=30,
                        init_attempts=init_attempts,
                        proposal_failures=proposal_failures,
                        total_evals=total_evals,
                    ),
                })
                sym_hit, pb_valid = _hit_labels(tid, sampler, seed)
                record = {
                    "task_id": task_id,
                    "target_id": tid,
                    "arm": arm,
                    "seed": seed,
                    "status": "ok",
                    "screen_status": "completed",
                    "failure_kind": None,
                    "error": None,
                    "total_evaluations": total_evals,
                    "chains_requested": 100,
                    "chains_completed": completed,
                    "modes_written": 9,
                    "manifest_sha256": manifest_sha,
                    "poses_pdbqt_sha256": _sha(f"pdbqt-{arm}-{task_id}"),
                    "poses_sdf_sha256": _sha(f"sdf-{arm}-{task_id}"),
                    "scores_tsv_sha256": _sha(f"tsv-{arm}-{task_id}"),
                    "task_dir": rel_task_dir,
                }
                records.append(record)
                rows.append({
                    **record,
                    "receptor_tier": "strict-275",
                    "receptor_scope": "full",
                    "ligand_identity_match": id_match,
                    "sym_first_hit": sym_hit,
                    "top1_pb_valid": pb_valid,
                    "top1_joint_hit": sym_hit == 1 and pb_valid,
                })

    if shuffle_orders:
        records = records[::-1]
        rows = rows[1::2] + rows[0::2]

    _write_json(rematch_dir / "sealed_gpu_receipt.json", {
        "schema_version": "pb2-308-gpu-sealed-receipt-v1",
        "prepared_manifest_path": str(prep_path),
        "prepared_manifest_sha256": prep_sha,
        "seeds": SEEDS,
        "arms": [arm for arm, _ in ARMS],
        "total_targets": len(TARGETS),
        "total_tasks": len(records),
        "dock_failures": 0,
        "arm_provenance": arm_provenance,
        "records": records,
    })
    _write_json(rematch_dir / "rows.json", rows)

    return {
        "rematch_dir": rematch_dir,
        "data_root": data_root,
        "prepared_manifest": prep_path,
        "prepared_manifest_sha256": prep_sha,
        "leakage_audit": leak_path,
    }


class Pb2EffortStrataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _fixture(self, name: str = "fx", **kwargs) -> dict:
        return _build_fixture(self.root / name, **kwargs)

    def _report(self, fx: dict, **kwargs) -> list[dict]:
        return mod.build_report(
            fx["rematch_dir"], fx["prepared_manifest"], fx["leakage_audit"], data_root=fx["data_root"], **kwargs
        )

    def _assert_rejects(self, fx: dict, pattern: str, **kwargs) -> None:
        with self.assertRaisesRegex(ValueError, pattern):
            self._report(fx, **kwargs)

    def _edit_json(self, path: Path, edit) -> str:
        doc = json.loads(path.read_text())
        edit(doc)
        return _write_json(path, doc)

    def _edit_sealed(self, fx: dict, edit, key: tuple[str, str, int] = DEFAULT_KEY) -> None:
        """Apply `edit` to the matching entry in both the receipt and rows.json."""
        def apply(doc):
            for item in doc["records"] if isinstance(doc, dict) else doc:
                if (item["arm"], item["target_id"], item["seed"]) == key:
                    edit(item)

        for name in ("sealed_gpu_receipt.json", "rows.json"):
            self._edit_json(fx["rematch_dir"] / name, apply)

    def _manifest_path(self, fx: dict, key: tuple[str, str, int] = DEFAULT_KEY) -> Path:
        arm, tid, seed = key
        return fx["data_root"] / f"results/{arm}/tasks/{tid}__s{seed}/manifest.json"

    def _edit_manifest(self, fx: dict, edit, key: tuple[str, str, int] = DEFAULT_KEY, **sealed) -> None:
        """Edit a task manifest and re-seal its SHA-256 (plus any `sealed` record fields)."""
        sha = self._edit_json(self._manifest_path(fx, key), edit)
        self._edit_sealed(fx, lambda item: item.update(sealed, manifest_sha256=sha), key)

    def test_exact_counts_strata_and_sampler_boundary(self):
        fx = self._fixture()
        with patch.object(mod, "decompose_effort", wraps=mod.decompose_effort) as spy:
            out = self._report(fx, prepared_manifest_sha256=fx["prepared_manifest_sha256"])

        # 2 random-start arms x 5 targets x 2 seeds = 20 decompose_effort calls; 0 for G2/G3.
        self.assertEqual(spy.call_count, 20)
        self.assertEqual(len(out), 2 * 3 * 4)
        by_key = {(r["cohort"], r["torsion_band"], r["arm"]): r for r in out}

        def check(key, **expected):
            self.assertEqual({k: by_key[key][k] for k in expected}, expected, key)

        # Hits: T1 (2 top1, 1 joint), T2 (1 top9), T3 (2 top1, 2 joint), T4 (1 top9), T5 unresolved (0).
        check(
            ("full", "all", "G0_deep_default"),
            init_sampler="random", targets=5, unresolved_targets=1, tasks=10,
            top1_sym_hits=4, top9_sym_hits=6, top1_joint_hits=3,
            chains_requested=1000, chains_completed=980, missing_chains=20,
            tasks_with_chain_shortfall=10, max_missing_chains=2, missing_proposals=600,
            total_evaluations=2_500_000, init_attempts=1080, init_failures=100, proposal_failures=50,
        )
        # Full / ge8 includes T2 (8), T4 (12), T5_UNRESOLVED (9).
        check(
            ("full", "ge8", "G0_deep_default"),
            targets=3, unresolved_targets=1, tasks=6, top1_sym_hits=0, top9_sym_hits=2, top1_joint_hits=0,
        )
        # Full / lt8 includes T1 (2), T3 (7).
        check(
            ("full", "lt8", "G0_deep_default"),
            targets=2, unresolved_targets=0, tasks=4, top1_sym_hits=4, top9_sym_hits=4, top1_joint_hits=3,
        )
        # Strict against both panels: T1 (2 top1, 2 top9, 1 joint) and T2 (1 top1, 2 top9, 1 joint).
        # Torsion-bank arms must NOT infer initialization or proposal failures.
        check(
            ("strict_both", "all", "G2_deep_s05_wide_core"),
            init_sampler="torsion-bank", targets=2, unresolved_targets=0, tasks=4,
            top1_sym_hits=3, top9_sym_hits=4, top1_joint_hits=2,
            missing_chains=100, missing_proposals=3000, total_evaluations=760_000,
            init_attempts=400, init_failures=100, proposal_failures=16,
        )
        check(("full", "all", "G3_deep_v2_promoted"), init_attempts=1110, init_failures=140, proposal_failures=60)

        # lt8 + ge8 == all for every additive count column across all cohorts and arms.
        additive = (
            "targets", "unresolved_targets", "tasks", "top1_sym_hits", "top9_sym_hits",
            "top1_joint_hits", "chains_requested", "chains_completed", "missing_chains",
            "tasks_with_chain_shortfall", "missing_proposals", "total_evaluations",
            "total_local_solves", "failed_local_solves",
        )
        for cohort in mod.COHORTS:
            for arm, _ in ARMS:
                whole, low, high = (by_key[(cohort, band, arm)] for band in ("all", "lt8", "ge8"))
                for col in additive:
                    self.assertEqual(whole[col], low[col] + high[col], f"{cohort}/{arm}/{col}")

    def test_order_independence_and_cli_reproducibility(self):
        outputs = []
        for name, shuffle, pyseed in (("ordered", False, "1"), ("shuffled", True, "987")):
            fx = self._fixture(name, shuffle_orders=shuffle)
            out_csv = self.root / f"{name}.csv"
            cmd = [
                sys.executable,
                str(SCRIPT),
                "--rematch-dir", str(fx["rematch_dir"]),
                "--prepared-manifest", str(fx["prepared_manifest"]),
                "--prepared-manifest-sha256", fx["prepared_manifest_sha256"],
                "--leakage-audit", str(fx["leakage_audit"]),
                "--data-root", str(fx["data_root"]),
                "--out", str(out_csv),
            ]
            proc = subprocess.run(
                cmd, check=True, capture_output=True, text=True,
                env=dict(os.environ, PYTHONHASHSEED=pyseed),
            )
            self.assertEqual(proc.stdout, "")
            outputs.append(out_csv.read_text(encoding="utf-8"))
        self.assertEqual(outputs[0], outputs[1])
        parsed = list(csv.DictReader(io.StringIO(outputs[0])))
        self.assertEqual(len(parsed), 24)
        self.assertEqual(list(parsed[0].keys()), mod.CSV_FIELDS)

    def test_rejects_missing_duplicate_extra_and_drift(self):
        fx = self._fixture()
        rows_path = fx["rematch_dir"] / "rows.json"
        rows = json.loads(rows_path.read_text())
        drifted = [dict(rows[0], total_evaluations=rows[0]["total_evaluations"] + 1), *rows[1:]]
        for variant, pattern in (
            (rows[:-1], "missing"),
            (rows + [rows[0]], "duplicate"),
            (rows + [dict(rows[0], target_id="EXTRA_TARGET")], "unexpected"),
            (drifted, "drift on total_evaluations"),
        ):
            with self.subTest(pattern):
                _write_json(rows_path, variant)
                self._assert_rejects(fx, pattern)

        _write_json(rows_path, rows)
        self._assert_rejects(fx, "--prepared-manifest-sha256", prepared_manifest_sha256="0" * 64)

    def test_rejects_manifest_sha_ligand_hash_torsion_drift_and_failures(self):
        # 1. Task manifest SHA drift.
        fx = self._fixture("sha")
        self._edit_json(self._manifest_path(fx), lambda m: m["effort"].update(total_evaluations=1))
        self._assert_rejects(fx, "manifest.json SHA-256 mismatch")

        # 2. Ligand fdmol_sha256 mismatch (even if sealed manifest_sha256 is re-signed).
        fx = self._fixture("ligand")
        self._edit_manifest(fx, lambda m: m["inputs"]["ligand"].update(fdmol_sha256="f" * 64))
        self._assert_rejects(fx, "ligand fdmol_sha256 mismatch")

        # 3. active_torsion_count drift across arms for the same target.
        fx = self._fixture("torsion")
        self._edit_manifest(
            fx,
            lambda m: m["inputs"]["ligand"].update(active_torsion_count=9),
            ("G1_deep_wide_core", "T1_LOW_STRICT", 42),
        )
        self._assert_rejects(fx, "active_torsion_count drift")

        # 4. Unsupported failure row is refused rather than dropped.
        fx = self._fixture("failed")
        self._edit_sealed(fx, lambda item: item.update(status="dock_failed"))
        self._assert_rejects(fx, "unsupported non-ok task status")

    def test_torsion_bank_rejects_impossible_phase_totals_without_assuming_retry_cap(self):
        for idx, failures in enumerate((-1, 30 * 75 + 1)):
            with self.subTest(proposal_failures=failures):
                fx = self._fixture(f"phase{idx}")
                effort = _make_effort(
                    requested=100, completed=75, steps=30, init_attempts=100,
                    proposal_failures=failures, total_evals=190_000,
                )
                self._edit_manifest(
                    fx, lambda m: m.update(effort=effort), ("G2_deep_s05_wide_core", "T1_LOW_STRICT", 42)
                )
                self._assert_rejects(fx, "torsion-bank proposal failures")

    def test_random_start_rejects_single_start_effort_and_leakage_checks_fail_closed(self):
        # Random-start G0 with single-start effort must fail decompose_effort.
        fx = self._fixture("single")
        effort = _make_effort(
            requested=100, completed=75, steps=30, init_attempts=100, proposal_failures=4, total_evals=190_000
        )
        self._edit_manifest(fx, lambda m: m.update(effort=effort), chains_completed=75, total_evaluations=190_000)
        self._assert_rejects(fx, "initialization or proposal failures")

        # Leakage audit schema, intersection drift, and unresolved-in-strict checks.
        fx = self._fixture("leak")
        leak = json.loads(fx["leakage_audit"].read_text())
        unresolved = json.loads(json.dumps(leak))
        unresolved["dev_vs_pb2"]["clean_strict_ids"].append("T5_UNRESOLVED")
        unresolved["dev_vs_pb2"]["clean_strict_count"] += 1
        for variant, pattern in (
            (dict(leak, schema="fd-leakage-audit-v1"), "unsupported leakage audit schema"),
            (dict(leak, pb2_strict_against_both={"count": 1, "ids": ["T1_LOW_STRICT"]}), "disagrees with dev_vs_pb2"),
            (unresolved, "unresolved target in clean_strict_ids"),
        ):
            with self.subTest(pattern):
                _write_json(fx["leakage_audit"], variant)
                self._assert_rejects(fx, pattern)

    def test_shared_fields_require_presence_and_matching_types(self):
        fx = self._fixture()
        paths = [fx["rematch_dir"] / name for name in ("sealed_gpu_receipt.json", "rows.json")]
        originals = [path.read_bytes() for path in paths]

        def restore():
            for path, data in zip(paths, originals):
                path.write_bytes(data)

        # Absent on both sides must not compare equal as None == None.
        for field in mod.SHARED_RECORD_FIELDS:
            with self.subTest(absent=field):
                restore()
                self._edit_sealed(fx, lambda item: item.pop(field))
                self._assert_rejects(fx, f"missing shared field {field}")

        # Numerically equal values of a different type in rows.json only.
        for field in mod.SHARED_COUNT_FIELDS:
            with self.subTest(retyped=field):
                restore()
                self._edit_json(paths[1], lambda rows: rows[0].update({field: float(rows[0][field])}))
                self._assert_rejects(fx, f"drift on {field}")

        # Wrong types or signs that agree on both sides.
        for field in mod.SHARED_COUNT_FIELDS:
            for bad in (True, 9.0, "9", None, -1):
                with self.subTest(field=field, bad=bad):
                    restore()
                    self._edit_sealed(fx, lambda item: item.update({field: bad}))
                    self._assert_rejects(fx, f"invalid {field}")

    def test_modes_written_is_bounded(self):
        fx = self._fixture()
        self._edit_manifest(fx, lambda m: m["effort"].update(num_modes_written=10), modes_written=10)
        self._assert_rejects(fx, "invalid modes_written")

        # Zero is allowed when no hit is claimed.
        self._edit_manifest(fx, lambda m: m["effort"].update(num_modes_written=0), modes_written=0)
        self._edit_json(
            fx["rematch_dir"] / "rows.json",
            lambda rows: [r.update(sym_first_hit=0, top1_joint_hit=False) for r in rows if r["modes_written"] == 0],
        )
        self.assertEqual(len(self._report(fx)), 24)

    def test_requires_exactly_30_mc_steps(self):
        fx = self._fixture()
        for steps in (29, 31, 30.0, True, None):
            with self.subTest(steps=steps):
                self._edit_manifest(fx, lambda m: m["configuration"].update(mc_steps_per_chain=steps))
                self._assert_rejects(fx, "invalid mc_steps_per_chain")

    def test_task_integer_fields_reject_numerically_equal_nonintegers(self):
        for field in ('seed', 'local_max_evaluations', 'exhaustiveness', 'exit_code'):
            with self.subTest(field=field):
                fx = self._fixture()

                def edit(manifest):
                    section = manifest if field == 'exit_code' else manifest['configuration']
                    section[field] = False if field == 'exit_code' else float(section[field])

                self._edit_manifest(fx, edit)
                self._assert_rejects(fx, 'task manifest|task configuration')

    def test_known_torsion_bank_arm_sampler_is_never_inferred(self):
        fx = self._fixture()
        path = fx["rematch_dir"] / "sealed_gpu_receipt.json"
        original = path.read_bytes()
        for arm in ("G2_deep_s05_wide_core", "G3_deep_v2_promoted"):
            for declared in ({}, {"init_sampler": "random"}, {"init_sampler": None}):
                with self.subTest(arm=arm, declared=declared):
                    def edit(doc):
                        for entry in doc["arm_provenance"]:
                            if entry["arm"] == arm:
                                del entry["configuration"]["init_sampler"]
                                entry["configuration"].update(declared)

                    path.write_bytes(original)
                    self._edit_json(path, edit)
                    self._assert_rejects(fx, f"{arm}: known torsion-bank arm must declare")

    def test_rejects_duplicate_keys_and_nonfinite_numbers(self):
        fx = self._fixture()
        paths = (
            fx["rematch_dir"] / "sealed_gpu_receipt.json",
            fx["rematch_dir"] / "rows.json",
            fx["prepared_manifest"],
            fx["leakage_audit"],
            self._manifest_path(fx),
        )
        cases = [('{"a": 1, "a": 1}', "duplicate JSON key")]
        cases += [('{"a": %s}' % n, "non-finite JSON number") for n in ("NaN", "Infinity", "-Infinity", "1e999")]
        for path in paths:
            original = path.read_bytes()
            for text, pattern in cases:
                with self.subTest(file=path.name, text=text):
                    path.write_text(text)
                    self._assert_rejects(fx, pattern)
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
