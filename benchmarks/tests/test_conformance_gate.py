"""Qualification policy tests. The measured Rust matrix runs in its own lane."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "conformance_gate", Path(__file__).resolve().parents[1] / "conformance_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
RELEASE_SPEC = importlib.util.spec_from_file_location(
    "release_matrix", Path(__file__).resolve().parents[1] / "release_matrix.py")
release_matrix = importlib.util.module_from_spec(RELEASE_SPEC)
RELEASE_SPEC.loader.exec_module(release_matrix)
ARTIFACT = "a" * 64
PTX = "b" * 64


def matrix(cpu_only=False):
    rows = []
    for key, case in gate.CASES.items():
        gpu = case.backend == "cuda"
        unrun = cpu_only and gpu
        rows.append(dict(**case.policy(), row_id=key, status="not_run" if unrun else "passed",
                         artifact_digest=ARTIFACT, ptx_sha256=PTX if gpu else None,
                         observed_error=None if unrun else case.absolute,
                         device_evaluated=gpu and not unrun))
        if key in gate.COMPONENT_REFERENCES:
            rows[-1].update(components=dict(gate.COMPONENT_REFERENCES[key]), observed_error=0)
        if key == "cuda-ad4-grid-minimize" and not unrun:
            rows[-1].update(ad4_grid_work=dict(gate.AD4_GRID_WORK), observed_error=0)
        elif case.operation == "minimize" and not unrun:
            rows[-1].update(minimum=minimum_fixture(case.profile), observed_error=0)
        if case.profile == "ferrum-s1":
            rows[-1].update(gate.S1_PROVENANCE)
            if case.operation == "score-gradient":
                gradient = [0.1] * len(gate.S1_GRADIENT_CHART)
                rows[-1].update(observed_error=0, gradient=dict(
                    chart=list(gate.S1_GRADIENT_CHART), step=gate.S1_GRADIENT_STEP,
                    **{key: list(gradient) for key in ("interaction", "interaction_fd", "objective", "objective_fd")},
                ))
            if case.operation == "minimize":
                rows[-1]["max_atom_displacement_angstrom"] = 0.25
    payload = dict(schema_version=gate.SCHEMA, rows=rows, hardware_available=not cpu_only, suite_exit_code=0)
    if not cpu_only:
        payload["cuda_execution"] = dict(
            ptx_sha256=PTX, ptx_source="rust-bundled", kernel_ms=0.1,
            batches_executed=1, driver_version=13000, device_name="test GPU",
        )
    return payload


def minimum_fixture(profile):
    analytic = profile in ("vina", "vinardo")
    def score(final):
        penalty = 0.0 if final else 1.0
        if profile == "ad4":
            reported = gate.COMPONENT_REFERENCES["score-ad4-components"]["ad4_inter_plus_tors_kcal_mol"]
            inter = (reported - 0.2983) if not final else 0.0
            reported = inter + 0.2983
            return dict(reported_score=reported, intermolecular=inter, intramolecular=0.5,
                        box_penalty=penalty, search_objective=inter + 0.5 + penalty,
                        torsdof=1, torsional_penalty=0.2983, inter_plus_torsion=reported)
        if profile in ("ferrum-s0", "ferrum-s1"):
            reference = gate.COMPONENT_REFERENCES[f"score-{profile}-components"]
            terms = {key: reference[key] for key in gate.S0_TERMS}
            terms.update({key: reference.get(f"interaction_{key}", 0) for key in gate.FERRUM_FEATURES})
            if final:
                terms = {key: value / 2 for key, value in terms.items()}
            reported = sum(terms.values())
            return dict(terms, reported_score=reported,
                        box_penalty=penalty, search_objective=reported + penalty)
        inter = -2.0 if final else -1.0
        return dict(reported_score=inter, intermolecular=inter, intramolecular=0.25,
                    intramolecular_reference=0.25, conformational_divisor=1.0,
                    box_penalty=penalty, constraint_penalty=0, search_objective=inter + 0.25 + penalty)

    initial, final = score(False), score(True)
    local = 7 if analytic else gate.MINIMIZE_BUDGET
    return dict(
        schema_version="fd-minimize-v1" if analytic else "fd-minimize-direct-v1",
        initial=initial, initial_replay=dict(initial), final=final, replay=dict(final),
        score_only_reported_score=initial["reported_score"], termination="maximum-evaluations",
        local_limit=gate.MINIMIZE_BUDGET, local_joint_evaluations=local, local_iterations=1,
        total_evaluations=local + int(analytic),
        initial_evaluation="cpu-molecular-value-gradient" if analytic else "included-in-local-budget",
        initial_joint_evaluations=int(analytic),
        artifact_sha256=dict.fromkeys(("manifest.json", "poses.pdbqt", "poses.sdf"), ARTIFACT),
    )


def validate(data, cpu=False):
    return gate.validate(data, ARTIFACT, PTX, cpu)


def row(data, key):
    return next(r for r in data["rows"] if r["row_id"] == key)


class ConformanceTests(unittest.TestCase):
    def rejected(self, data, reason, cpu=False):
        report = validate(data, cpu)
        self.assertEqual(report["qualification"], "rejected")
        self.assertIn(reason, "\n".join(report["errors"]))

    def test_ad4_grid_work_distinguishes_solver_budget_from_device_replay(self):
        data = matrix()
        row(data, "cuda-ad4-grid-minimize")["ad4_grid_work"]["total_evaluations"] = 1
        self.rejected(data, "CUDA AD4 grid minimization work or source differs")

    def test_live_complete_matrix_including_absolute_limits(self):
        report = validate(matrix())
        self.assertEqual(report["qualification"], "live_gpu_qualified")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["expected_ptx_sha256"], PTX)
        self.assertEqual(len(report["rows"]), 24)

    def test_required_components_reject_swaps_with_unchanged_total(self):
        for key, a, b in (
            ("score-ad4-components", "vdw", "hbond"),
            ("score-ferrum-s0-components", "inter_lj_repulsive", "intra_lj_repulsive"),
            ("score-ferrum-s1-components", "interaction_hydrophobic", "interaction_hydrogen_bond"),
            ("score-ad4-imported-maps", "signed_charge", "absolute_charge"),
        ):
            with self.subTest(key=key):
                data = matrix(True)
                measurement = row(data, key)["components"]
                measurement[a], measurement[b] = measurement[b], measurement[a]
                self.rejected(data, "differs from the independent component reference", True)
                del row(data, key)["components"]
                self.rejected(data, "missing or invalid component evidence", True)
                data["rows"].remove(row(data, key))
                self.rejected(data, f"missing row ID {key}", True)

    def test_minimize_requires_independent_replay_and_accounted_work(self):
        for profile in ("vina", "vinardo", "ad4", "ferrum-s0", "ferrum-s1"):
            key = f"minimize-{profile}-direct"
            with self.subTest(profile=profile):
                data = matrix(True)
                minimum = row(data, key)["minimum"]
                minimum["replay"]["reported_score"] += 0.5
                self.rejected(data, "minimize scoring and replay disagree", True)
                minimum["replay"]["reported_score"] = minimum["final"]["reported_score"]
                minimum["total_evaluations"] += 1
                self.rejected(data, "minimize termination or evaluation accounting", True)
                del minimum["artifact_sha256"]["poses.pdbqt"]
                self.rejected(data, "invalid minimize artifact hashes", True)
                del row(data, key)["minimum"]
                self.rejected(data, "missing or invalid minimize evidence", True)
                data["rows"].remove(row(data, key))
                self.rejected(data, f"missing row ID {key}", True)

    def test_partial_s1_rows_require_exact_profile_and_feature_provenance(self):
        for key in ("score-ferrum-s1-components", "gradient-ferrum-s1-direct", "minimize-ferrum-s1-direct"):
            for field in gate.S1_PROVENANCE:
                with self.subTest(key=key, field=field):
                    data = matrix(True)
                    row(data, key)[field] = ARTIFACT
                    self.rejected(data, "S1 profile or declared feature provenance differs", True)

    def test_partial_s1_gradient_requires_finite_differences_at_the_frozen_chart(self):
        key = "gradient-ferrum-s1-direct"
        data = matrix(True)
        measurement = row(data, key)
        gradient = measurement["gradient"]
        gradient["interaction"][0] += 2e-6
        self.rejected(data, "S1 gradient differs from the central finite differences", True)
        gradient["interaction"][0] = gradient["interaction_fd"][0]
        gradient["objective_fd"].pop()
        self.rejected(data, "invalid S1 gradient vectors", True)
        gradient["objective_fd"] = list(gradient["objective"])
        gradient["step"] *= 10
        self.rejected(data, "S1 gradient chart or step differs", True)
        data["rows"].remove(measurement)
        self.rejected(data, f"missing row ID {key}", True)

    def test_partial_s1_minimize_rejects_stationary_geometry_and_term_swaps(self):
        key = "minimize-ferrum-s1-direct"
        data = matrix(True)
        measurement = row(data, key)
        measurement["max_atom_displacement_angstrom"] = 0
        self.rejected(data, "S1 replay lacks a moved ligand", True)
        measurement["max_atom_displacement_angstrom"] = 0.25
        for stage in ("initial", "initial_replay"):
            score = measurement["minimum"][stage]
            score["hydrophobic"], score["hydrogen_bond"] = score["hydrogen_bond"], score["hydrophobic"]
        self.rejected(data, "S1 start differs from the independent component reference", True)

    def test_minimize_rejects_matching_values_with_wrong_reporting_rule(self):
        data = matrix(True)
        minimum = row(data, "minimize-ad4-direct")["minimum"]
        for stage in ("final", "replay"):
            score = minimum[stage]
            score["reported_score"] = score["search_objective"]
        self.rejected(data, "minimize reporting or objective identities disagree", True)

    def test_minimize_rejects_extreme_finite_values(self):
        data = matrix(True)
        minimum = row(data, "minimize-ad4-direct")["minimum"]
        for stage in ("final", "replay"):
            minimum[stage].update(intermolecular=10**308, intramolecular=10**308, box_penalty=0.5)
        self.rejected(data, "minimize reporting or objective identities disagree", True)

    def test_cpu_label_requires_explicit_opt_out(self):
        self.assertEqual(validate(matrix(True), True)["qualification"], "cpu_only_not_gpu_qualified")
        self.assertEqual(validate(matrix(), True)["qualification"], "cpu_only_not_gpu_qualified")
        self.rejected(matrix(True), "required case did not pass")
        data = matrix()
        for unavailable in (False, None, "false", 1):
            data["hardware_available"] = unavailable
            self.rejected(data, "full qualification requires live GPU hardware")
        del data["hardware_available"]
        self.rejected(data, "hardware_available must be")

    def test_all_required_nonpassing_statuses(self):
        for cpu in (True, False):
            for key in ("score-vina-grid", "cuda-dock"):
                for status in ("failed", "skipped", "ignored", "not_run", "green", None):
                    if cpu and key == "cuda-dock" and status == "not_run":
                        continue
                    with self.subTest(cpu=cpu, key=key, status=status):
                        data = matrix(cpu)
                        row(data, key)["status"] = status
                        self.rejected(data, "required case did not pass", cpu)

    def test_missing_duplicate_unknown_and_downgraded_cases(self):
        data = matrix()
        data["rows"].remove(row(data, "cuda-ensemble"))
        self.rejected(data, "missing row ID cuda-ensemble")
        data["rows"].append(data["rows"][0])
        self.rejected(data, "duplicate row ID")
        for change in ({"row_id": ""}, {"row_id": []}, {"row_id": "unexpected"},
                       {"expected_gate": "optional"}, {"expected_gate": "required_cpu"},
                       {"profile": "ad4"}, {"operation": "mock"}, {"objective_mode": "direct"},
                       {"search_or_optimizer": "none"}, {"backend": "cpu"}):
            with self.subTest(change=change):
                data = matrix()
                row(data, "cuda-dock").update(change)
                self.assertEqual(validate(data)["qualification"], "rejected")

    def test_every_field_required_and_schema_checked(self):
        for key in gate.FIELDS:
            data = matrix()
            del data["rows"][0][key]
            with self.subTest(key=key):
                self.assertTrue(validate(data)["errors"])
        for bad in ([], {}, {"schema_version": "future"}, {"schema_version": gate.SCHEMA, "rows": {}}):
            with self.assertRaises(ValueError):
                validate(bad)
        for rows in ([], [None], [3]):
            self.rejected(dict(matrix(), rows=rows), "missing row ID")

    def test_provenance_and_mock_or_fallback_guards(self):
        for key, field, value, reason in [
            ("cuda-dock", "ptx_sha256", "0"*64, "PTX provenance mismatch"),
            ("cuda-screen", "ptx_sha256", None, "PTX provenance mismatch"),
            ("status", "ptx_sha256", PTX, "PTX provenance mismatch"),
            ("ensemble-singleton", "artifact_digest", "0"*64, "artifact digest mismatch"),
            ("cuda-dock", "artifact_digest", None, "artifact digest mismatch"),
            ("cuda-ensemble", "device_evaluated", False, "device evidence inconsistent"),
            ("cuda-dock", "device_evaluated", 1, "device evidence inconsistent"),
            ("cuda-screen", "device_evaluated", "true", "device evidence inconsistent"),
            ("status", "device_evaluated", True, "device evidence inconsistent"),
        ]:
            with self.subTest(field=field, value=value):
                data = matrix()
                row(data, key)[field] = value
                self.rejected(data, reason)
        for field, value, reason in [("device_evaluated", True, "device evidence"),
                                     ("ptx_sha256", None, "PTX provenance"),
                                     ("observed_error", 0, "unexecuted row")]:
            data = matrix(True)
            row(data, "cuda-screen")[field] = value
            self.rejected(data, reason, True)

    def test_numeric_measurements_and_policy_are_fail_closed(self):
        for bad in (0.02001, -1, "0", True, None, float("nan"), float("inf")):
            data = matrix()
            row(data, "cuda-dock")["observed_error"] = bad
            self.rejected(data, "observed error")
        for bad in (None, 0, {}, {"absolute": True}, {"absolute": -1}, {"absolute": "0"},
                    {"absolute": float("inf")}, {"absolute": 1000}, {"relative": 0}):
            data = matrix()
            row(data, "cuda-dock")["tolerances"] = bad
            self.rejected(data, "tolerances differs")
        data = matrix()
        row(data, "status")["tolerances"] = {"absolute": False}
        self.rejected(data, "invalid absolute tolerance")

    def test_optional_failures_remain_visible_without_downgrading_required_cases(self):
        for status in ("skipped", "failed", "passed"):
            data = matrix()
            extra = dict(row(data, "status"), row_id="optional-detail", expected_gate="optional",
                         status=status, observed_error=0 if status == "passed" else None)
            data["rows"].append(extra)
            self.assertEqual(validate(data)["qualification"], "live_gpu_qualified")
            extra["status"] = "not_run"
            self.rejected(data, "not_run requires", True)

    def test_runtime_device_record_must_agree_with_rows(self):
        device = dict(ptx_sha256=PTX, ptx_source="rust-bundled", kernel_ms=0.1,
                      batches_executed=1, driver_version=13000, device_name="test GPU")
        data = dict(matrix(), cuda_execution=device)
        self.assertFalse(validate(data)["errors"])
        for change in ({"ptx_sha256": ARTIFACT}, {"ptx_source": "mock"}, {"driver_version": 0},
                       {"kernel_ms": 0}, {"batches_executed": False}, {"device_name": ""}):
            self.rejected(dict(data, cuda_execution=dict(device, **change)), "CUDA execution record")
        self.rejected(dict(data, hardware_available=False), "requires observed hardware")
        self.rejected(dict(data, cuda_execution=[]), "CUDA execution record")
        missing_device = matrix()
        del missing_device["cuda_execution"]
        self.rejected(missing_device, "requires a CUDA execution record")
        missing_device["cuda_execution"] = None
        self.rejected(missing_device, "requires a CUDA execution record")

    def test_suite_exit_is_an_independent_gate(self):
        for code in (1, 101, None, False):
            self.rejected(dict(matrix(), suite_exit_code=code), "test process did not exit")
        missing_code = matrix()
        del missing_code["suite_exit_code"]
        self.rejected(missing_code, "requires suite_exit_code == 0")

    def test_json_and_markdown_cli_modes_and_independent_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "binary"
            binary.write_bytes(b"test executable")
            data = matrix(True)
            for r in data["rows"]:
                r["artifact_digest"] = gate.sha256(binary)
                if r["backend"] == "cuda":
                    r["ptx_sha256"] = gate.bundle_sha()
            src = root / "input.json"
            src.write_text(json.dumps(data))
            base = ["--input", str(src), "--artifact", str(binary)]
            out = root / "out.json"
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["qualification"], "cpu_only_not_gpu_qualified")
            self.assertEqual(gate.main(base + ["--require-gpu", "--out", str(out)]), 1)
            self.assertEqual(json.loads(out.read_text())["qualification"], "rejected")
            md = root / "out.md"
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(md)]), 0)
            for expected in ("cpu_only_not_gpu_qualified", "score-vina-grid", "not_run", "cuda-dock"):
                self.assertIn(expected, md.read_text())
            binary.write_bytes(b"substitution")
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(out)]), 1)
            self.assertIn("artifact digest mismatch", out.read_text())
            for args in (["--allow-gpu-not-run", "--require-gpu"], ["--out", str(src)],
                         ["--out", str(root / "wrong.txt")]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    gate.main(base + args)

    def test_invalid_json_even_in_ignored_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "input"
            for contents in ('{"unused":NaN}', '{"unused":Infinity}', '{"unused":1e999}',
                             '{"rows":[],"rows":[]}', '[bad'):
                file.write_text(contents)
                with self.subTest(contents=contents), self.assertRaises(ValueError):
                    gate.read_json(file)

    def test_ptx_bytes_checked_against_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"ptx_sha256": PTX, "ptx_path": "fd_cuda_kernels.ptx"}))
            manifest.with_name("fd_cuda_kernels.ptx").write_bytes(b"changed")
            with mock.patch.object(gate, "BUNDLE", manifest), self.assertRaisesRegex(ValueError, "bundled PTX"):
                gate.bundle_sha()
            manifest.write_text(json.dumps({"ptx_sha256": PTX}))
            with mock.patch.object(gate, "BUNDLE", manifest), self.assertRaisesRegex(ValueError, "ptx_path"):
                gate.bundle_sha()

    def test_staged_artifact_is_pinned_and_prebuilt_runner_bypasses_cargo(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "binary"
            artifact.write_bytes(b"first")
            runner = Path(tmp) / "qa-runner"
            def mutate(command, **kwargs):
                self.assertEqual(command, [str(runner), "--test-threads=1"])
                self.assertEqual(kwargs["env"]["FD_WS26_ARTIFACT"], str(artifact))
                artifact.write_bytes(b"second")
                return mock.Mock(returncode=0)
            with mock.patch.object(gate.subprocess, "run", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "changed during conformance"):
                    gate.collect(artifact, PTX, True, runner, True)

    def test_collection_never_fills_missing_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "binary"
            artifact.write_bytes(b"binary")
            for cpu in (False, True):
                with mock.patch.object(gate.subprocess, "run") as runner:
                    runner.return_value.returncode = 0
                    data = gate.collect(artifact, PTX, cpu)
                    self.assertEqual("--include-ignored" in runner.call_args.args[0], not cpu)
                    self.assertEqual(runner.call_args.kwargs["env"]["FD_WS26_ARTIFACT"], str(artifact.resolve()))
                    self.assertEqual(len(data["rows"]), 4 if cpu else 0)
                    self.assertTrue(all(r["status"] == "not_run" for r in data["rows"]))
                    self.assertIn("missing row ID status", gate.validate(data, gate.sha256(artifact), PTX, cpu)["errors"])



class ReleaseMatrixTests(unittest.TestCase):
    doctor = dict(
        schema="fd-doctor-v1", discovery="not_probed", module_load="not_probed",
        pair_smoke="not_run", cuda_compiled=True, ptx=dict(sha256=PTX),
        build_operations=[
            "score-complex cpu direct — vina, vinardo, ferrum-s2",
            "minimize cuda grid — ad4",
            "dock cuda direct — ferrum-s0 (single-seed host MC with opt00)",
            "ensemble cpu grid — vina (grid search with declared CPU direct ranking)",
            "research API cuda grid — vinardo",
        ],
    )
    help_text = "  ferrumdock status\n  ferrumdock score-complex INPUT\n  ferrumdock export DATASET\n"
    bundle = dict(source_sha256="c" * 64, source_files={"src/abi.rs": "d" * 64})

    def project(self, report, doctor=None, cuda_blocker=None):
        return release_matrix.project(doctor or self.doctor, self.help_text, report,
                                      "revision", self.bundle,
                                      {"historical": [], "executable_smoke": []}, gate.CASES, cuda_blocker)

    def test_release_projection_preserves_scope_and_does_not_upgrade_related_rows(self):
        payload = self.project(validate(matrix(cpu_only=True), cpu=True),
                               cuda_blocker="no assigned device")
        rows = {release_matrix.identity(row): row for row in payload["rows"]}

        def lookup(operation, scope, backend, mode, profile):
            return rows[(operation, scope, backend, mode, profile)]

        self.assertEqual(payload["qualification"], "incomplete")
        self.assertEqual(lookup("score-complex", "prepared", "cpu", "direct", "vina")
                         ["current_case_status"], "passed")
        self.assertEqual(lookup("score-complex", "prepared", "cpu", "direct", "ferrum-s2")
                         ["current_case_status"], "not_run")
        self.assertEqual(lookup("score-complex", "native", "cpu", "direct", "vina")
                         ["current_case_status"], "not_run")
        self.assertEqual(lookup("minimize", "prepared", "cuda", "grid", "ad4")
                         ["current_case_status"], "blocked")
        self.assertIsNone(lookup("dock", "host-mc-opt00", "cuda", "direct", "ferrum-s0")
                          ["actual_backend"])
        self.assertEqual(lookup("dock", "prepared", "cuda", "grid", "ad4")
                         ["current_case_status"], "unsupported")
        self.assertIn(("export", "command", None, None, None), rows)

    def test_release_projection_rejects_a_different_binary_ptx(self):
        doc = dict(self.doctor, ptx=dict(sha256="e" * 64))
        with self.assertRaisesRegex(ValueError, "executable doctor PTX differs"):
            self.project(validate(matrix(cpu_only=True), cpu=True), doctor=doc)

    def test_suite_rejection_does_not_erase_individual_case_results(self):
        evidence = validate(matrix(cpu_only=True), cpu=True)
        evidence["errors"].append("test execution failed")
        result = self.project(evidence)
        vina = next(row for row in result["rows"] if row["operation"] == "score-complex"
                    and row["scope"] == "prepared" and row["profile"] == "vina")
        self.assertEqual(result["qualification"], "rejected")
        self.assertEqual(vina["current_case_status"], "passed")
        self.assertEqual(vina["ws26_cases"], ["score-vina-direct"])

    def test_explicit_failed_ws26_case_retains_failed_status(self):
        evidence = matrix(cpu_only=True)
        row = next(row for row in evidence["rows"] if row["row_id"] == "score-vina-direct")
        row["status"] = "failed"
        result = self.project(validate(evidence, cpu=True))
        vina = next(row for row in result["rows"] if row["operation"] == "score-complex"
                    and row["scope"] == "prepared" and row["profile"] == "vina")
        self.assertEqual(vina["current_case_status"], "failed")
        self.assertIsNone(vina["actual_backend"])

    def test_required_skip_rejects_gate_and_retains_skip_execution_status(self):
        evidence = matrix()
        row = next(row for row in evidence["rows"] if row["row_id"] == "cuda-ad4-grid-minimize")
        row.update(status="skipped", device_evaluated=False, observed_error=None)
        payload = self.project(validate(evidence))
        candidate = next(row for row in payload["rows"] if row["operation"] == "minimize")
        self.assertEqual(candidate["current_case_status"], "skipped")
        self.assertEqual(payload["qualification"], "rejected")

    def test_exact_smoke_preserves_open_defect_across_tool_checkout_revisions(self):
        defect = dict(id="test-defect", status="open", source="manifest.rs:1",
                      field="configuration.mc_steps_per_chain", detail="Incorrect field")
        catalog = {"historical": [], "executable_smoke": [{
            "id": "vina-smoke", "status": "passed-with-defect", "source_revision": "source",
            "scope": "Verified output excludes configuration.mc_steps_per_chain",
            "identity": ["score-complex", "native", "cpu", "direct", "vina"],
            "executable_sha256": ARTIFACT, "ptx_sha256": PTX, "defect": defect,
        }]}
        ws26 = validate(matrix(cpu_only=True), cpu=True)
        matching = release_matrix.project(self.doctor, self.help_text, ws26, "tool-checkout",
                                          self.bundle, catalog, gate.CASES)
        row = next(item for item in matching["rows"] if item.get("executable_smoke_case"))
        self.assertEqual(row["current_case_status"], "passed-with-defect")
        self.assertEqual(row["actual_backend"], "cpu")
        self.assertEqual(row["open_defect_id"], "test-defect")
        self.assertEqual(matching["executable_smoke"][0]["defect"], defect)
        self.assertEqual(matching["identity"]["candidate_source_revision"], "source")
        self.assertEqual(matching["identity"]["checkout_revision"], "tool-checkout")
        self.assertEqual(matching["qualification"], "incomplete")
        rendered = release_matrix.markdown(matching)
        self.assertIn("passed-with-defect", rendered)
        self.assertIn("test-defect", rendered)
        self.assertNotIn("tool-checkout", rendered)

        different = release_matrix.project(
            self.doctor, self.help_text, dict(ws26, expected_artifact_digest="c" * 64),
            "tool-checkout", self.bundle, catalog, gate.CASES,
        )
        self.assertEqual(different["executable_smoke"], [])
        self.assertIsNone(different["identity"]["candidate_source_revision"])

    def test_executable_source_mismatch_rejects_even_with_matching_ptx(self):
        doc = dict(self.doctor, source_revision="different")
        with self.assertRaisesRegex(ValueError, "executable source revision differs"):
            self.project(validate(matrix(cpu_only=True), cpu=True), doctor=doc)

    def test_optional_observation_cannot_qualify_a_new_operation(self):
        ws26 = validate(matrix(cpu_only=True), cpu=True)
        ws26["rows"].append(dict(
            row_id="optional-s2", operation="score-complex", objective_mode="direct",
            profile="ferrum-s2", backend="cpu", status="passed",
        ))
        report = self.project(ws26)
        candidate = next(row for row in report["rows"] if row["profile"] == "ferrum-s2"
                         and row["build_admission"] == "advertised")
        self.assertEqual(candidate["current_case_status"], "not_run")
        self.assertIn("optional-s2", [row["row_id"] for row in report["conformance"]["rows"]])

    def test_rejected_case_with_wrong_scope_does_not_mark_another_operation_failed(self):
        evidence = matrix(cpu_only=True)
        case = next(row for row in evidence["rows"] if row["row_id"] == "score-vina-direct")
        case["profile"] = "ferrum-s2"
        report = self.project(validate(evidence, cpu=True))
        rows = {release_matrix.identity(row): row for row in report["rows"]}
        self.assertEqual(rows[("score-complex", "prepared", "cpu", "direct", "vina")]
                         ["current_case_status"], "failed")
        self.assertEqual(rows[("score-complex", "prepared", "cpu", "direct", "ferrum-s2")]
                         ["current_case_status"], "not_run")

if __name__ == "__main__":
    unittest.main()
