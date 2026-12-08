#!/usr/bin/env python3
"""Collect or validate the WS26 cross-operation matrix using Python's stdlib."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "kernels/rust-ptx/manifest.json"
SCHEMA = "fd-ws26-conformance-v1"


class Case(NamedTuple):
    operation: str
    profile: str
    objective_mode: str
    backend: str
    search_or_optimizer: str
    absolute: float

    def policy(self):
        operation, profile, mode, backend, search, limit = self
        return dict(operation=operation, profile=profile, objective_mode=mode,
                    backend=backend, search_or_optimizer=search, tolerances={"absolute": limit},
                    expected_gate="required_gpu" if backend == "cuda" else "required_cpu")


CASES = {
    f"score-{profile}-{mode}": Case("score-complex", profile, mode, "cpu", "fixed-chart", 1e-10)
    for profile in ("vina", "vinardo") for mode in ("direct", "grid")
}
CASES.update({
    "ensemble-singleton": Case("ensemble", "vina", "grid+direct-rescore", "cpu", "mc/opt00", 1e-6),
    "screen-width": Case("screen", "vina", "grid", "cpu", "mc/opt00", 0),
    "failure-integrity": Case("failure-handling", "mixed", "validation", "cpu", "none", 0),
    "status": Case("status", "mixed", "capability", "cpu", "none", 0),
    "cuda-ad4-grid-minimize": Case("minimize", "ad4", "grid", "cuda", "opt00", 1e-3),
    "cuda-dock": Case("dock", "vina", "grid", "cuda", "mc/opt00", 0.02),
    "cuda-screen": Case("screen", "vina", "grid", "cuda", "mc/opt00", 0),
    "cuda-ensemble": Case("ensemble", "vina", "grid+direct-rescore", "cuda", "resident-mc/opt00", 0),
})
# Fixed scalar calculations for the WS26 synthetic receptor and prepared ligand.
# Keep these references independent of the observations imported from the runner.
COMPONENT_REFERENCES = {
    "score-ad4-components": {
        "vdw": 6.695783120580528, "hbond": 9.019745587690577,
        "elec": -0.030018490066204894, "desolv": 0.04463078498775414,
        "intermolecular_ad4_kcal_mol": 15.730141003192655, "torsdof_used": 1,
        "torsional_entropy_kcal_mol": 0.2983, "ad4_inter_plus_tors_kcal_mol": 16.028441003192654,
    },
    "score-ferrum-s0-components": {
        "inter_lj_repulsive": 13.766838276906297, "inter_lj_attractive": -3.3341710651442673,
        "inter_steric_barrier": 0.5461676677213787, "intra_lj_repulsive": 0.024086089843726694,
        "intra_lj_attractive": -0.061834846380884344, "ferrum_physical_score": 10.94108612294625,
    },
    "score-ferrum-s1-components": {
        "inter_lj_repulsive": 13.797327598469732, "inter_lj_attractive": -3.4699510920555476,
        "inter_steric_barrier": 0.5461676677213787, "intra_lj_repulsive": 0.024086089843726666,
        "intra_lj_attractive": -0.06183484638088431, "ferrum_physical_score": 10.835795417598405,
        "interaction_hydrophobic": -0.11097120245287849, "interaction_hydrogen_bond": -0.10360085408871701,
        "interaction_screened_formal_charge": -1.146556903988812,
        "ferrum_interaction_score": -1.3611289605304076, "ferrum_s1_score": 9.474666457067997,
    },
    "score-ad4-imported-maps": {
        "affinity": 11.7075, "signed_charge": 0.15, "absolute_charge": 4.15,
        "combined": 16.0075, "reported_score": 16.3058,
    },
}
CASES.update({
    "score-ad4-components": Case("score-complex", "ad4", "direct", "cpu", "none", 1e-9),
    "score-ferrum-s0-components": Case("score-complex", "ferrum-s0", "direct", "cpu", "none", 1e-9),
    "score-ferrum-s1-components": Case("score-complex", "ferrum-s1", "direct", "cpu", "none", 1e-9),
    "gradient-ferrum-s1-direct": Case("score-gradient", "ferrum-s1", "direct", "cpu", "fixed-chart", 1e-6),
    "score-ad4-imported-maps": Case("score-complex", "ad4", "imported-autogrid4", "cpu", "none", 1e-9),
})
CASES.update({
    f"minimize-{profile}-{mode}": Case("minimize", profile, mode, "cpu", "opt00", 1e-9)
    for profile, modes in (("vina", ("direct", "grid")), ("vinardo", ("direct", "grid")),
                           ("ad4", ("direct",)), ("ferrum-s0", ("direct",)), ("ferrum-s1", ("direct",)))
    for mode in modes
})
S0_TERMS = COMPONENT_REFERENCES["score-ferrum-s0-components"].keys() - {"ferrum_physical_score"}
COMMON_SCORE_FIELDS = {"reported_score", "box_penalty", "search_objective"}
AD4_SCORE_FIELDS = {"intermolecular", "intramolecular", "torsdof", "torsional_penalty",
                    "inter_plus_torsion"}
FERRUM_FEATURES = {"hydrophobic", "hydrogen_bond", "screened_formal_charge"}
S1_PROVENANCE = {
    "profile_id": "ferrum-s1-eff-ff-2.2-int-1.6-partial-v1",
    "profile_id_sha256": "3ace76daa1d4f0134bde79717cd5e31fd5d363baa9ea07de03f8606c422ffa56",
    "features_sha256": "f0b6a92e5da2841f54e7776135925e1049372250a854d1286cde64dd6b97e42e",
}
S1_GRADIENT_CHART = [0.02, -0.03, 0.04, 0.02, -0.04, 0.05, -0.06]
S1_GRADIENT_STEP = 1e-6
VINA_SCORE_FIELDS = {"intermolecular", "intramolecular", "intramolecular_reference",
                     "constraint_penalty", "conformational_divisor"}
MINIMIZE_BUDGET = 16
AD4_GRID_WORK = {
    "source": "native-analytic",
    "local_joint_evaluations": 1,
    "initial_energy_only_evaluations": 1,
    "final_energy_only_evaluations": 1,
    "total_evaluations": 3,
}
FIELDS = set(CASES["status"].policy()) | {
    "row_id", "status", "artifact_digest", "ptx_sha256", "observed_error", "device_evaluated"
}


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON number {token}")
        return value

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_float=finite, parse_constant=finite)


def bundle_ptx_path(manifest):
    rel = manifest.get("ptx_path")
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("kernel manifest requires a non-empty ptx_path")
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError("kernel manifest ptx_path must be relative")
    base = ROOT.resolve() if BUNDLE == ROOT / "kernels/rust-ptx/manifest.json" else BUNDLE.parent.resolve()
    candidate = (base / rel_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("kernel manifest ptx_path escapes bundle root") from exc
    return candidate


def bundle_sha():
    manifest = read_json(BUNDLE)
    actual = sha256(bundle_ptx_path(manifest))
    if actual != manifest["ptx_sha256"]:
        raise ValueError("bundled PTX differs from the kernel manifest")
    return actual


def nonnegative(value):
    return type(value) in (float, int) and value >= 0 and (type(value) is int or math.isfinite(value))


def finite_number(value):
    return type(value) in (float, int) and -sys.float_info.max <= value <= sys.float_info.max


def numeric_fields(values, fields):
    return (isinstance(values, dict) and values.keys() == fields
            and all(finite_number(value) for value in values.values()))


def component_errors(row, case, reference):
    values = row.get("components")
    if not numeric_fields(values, reference.keys()):
        return ["missing or invalid component evidence"]
    errors = [f"{field} differs from the independent component reference"
              for field, value in values.items() if abs(value - reference[field]) > case.absolute]
    maximum = max(abs(values[field] - expected) for field, expected in reference.items())
    if not errors and row["observed_error"] != maximum:
        errors.append("observed error differs from the independent component errors")
    return errors


def s1_gradient_errors(row, absolute):
    gradient = row.get("gradient")
    if (not isinstance(gradient, dict) or gradient.get("chart") != S1_GRADIENT_CHART
            or gradient.get("step") != S1_GRADIENT_STEP):
        return ["S1 gradient chart or step differs from the case policy"]
    keys = ("interaction", "interaction_fd", "objective", "objective_fd")
    dof = len(S1_GRADIENT_CHART)
    if any(not isinstance(gradient.get(key), list) or len(gradient[key]) != dof
           or not all(finite_number(value) for value in gradient[key]) for key in keys):
        return ["missing or invalid S1 gradient vectors"]
    if max(map(abs, gradient["interaction_fd"])) <= absolute:
        return ["S1 gradient lacks an informative interaction derivative"]
    maximum = max(abs(a - b) for key in ("interaction", "objective")
                  for a, b in zip(gradient[key], gradient[f"{key}_fd"]))
    if maximum > absolute or row["observed_error"] != maximum:
        return ["S1 gradient differs from the central finite differences"]
    return []


def minimum_semantics(score, profile, absolute):
    score = {key: float(value) for key, value in score.items()}
    if score["box_penalty"] < 0:
        return False
    if profile == "ad4":
        objective_energy = score["intermolecular"] + score["intramolecular"]
        reported = score["intermolecular"] + 0.2983
        checks = ((score["torsdof"], 1), (score["torsional_penalty"], 0.2983),
                  (score["inter_plus_torsion"], reported))
    elif profile in ("ferrum-s0", "ferrum-s1"):
        objective_energy = sum(score[key] for key in sorted(S0_TERMS))
        if profile == "ferrum-s1":
            objective_energy += sum(score[key] for key in sorted(FERRUM_FEATURES))
            checks = []
        else:
            checks = [(score[key], 0) for key in FERRUM_FEATURES]
        reported = objective_energy
    else:
        if score["conformational_divisor"] < 1 or score["constraint_penalty"] != 0:
            return False
        objective_energy = score["intermolecular"] + score["intramolecular"]
        reported = score["intermolecular"] / score["conformational_divisor"]
        checks = ((score["intramolecular_reference"], score["intramolecular"]),)
    checks = [*checks, (score["reported_score"], reported),
              (score["search_objective"], objective_energy + score["box_penalty"])]
    return all(abs(left - right) <= absolute for left, right in checks)


def minimum_errors(row, case):
    minimum = row.get("minimum")
    if not isinstance(minimum, dict):
        return ["missing or invalid minimize evidence"]
    profile = case.profile
    analytic = profile in ("vina", "vinardo")
    absolute = case.absolute
    fields = COMMON_SCORE_FIELDS | (VINA_SCORE_FIELDS if analytic else AD4_SCORE_FIELDS
                                  if profile == "ad4" else S0_TERMS | FERRUM_FEATURES)
    stages = ("initial", "initial_replay", "final", "replay")
    if not all(numeric_fields(minimum.get(stage), fields) for stage in stages):
        return ["missing or invalid minimize score fields"]
    initial, initial_replay, final, replay = (minimum[stage] for stage in stages)
    score_only = minimum.get("score_only_reported_score")
    if not finite_number(score_only):
        return ["missing or invalid minimize score-only evidence"]

    errors = []
    maximum = max(abs(initial["reported_score"] - score_only),
                  *(abs(initial[key] - initial_replay[key]) for key in fields),
                  *(abs(final[key] - replay[key]) for key in fields))
    if maximum > absolute or row["observed_error"] != maximum:
        errors.append("minimize scoring and replay disagree")
    if initial["box_penalty"] <= 0 or final["search_objective"] >= initial["search_objective"]:
        errors.append("minimize evidence lacks an informative start or improved objective")
    if not all(minimum_semantics(minimum[stage], profile, absolute) for stage in stages):
        errors.append("minimize reporting or objective identities disagree")
    if profile == "ad4" and abs(initial["reported_score"] -
                               COMPONENT_REFERENCES["score-ad4-components"]["ad4_inter_plus_tors_kcal_mol"]) > absolute:
        errors.append("minimize AD4 start differs from the independent reference")
    if profile == "ferrum-s0":
        reference = COMPONENT_REFERENCES["score-ferrum-s0-components"]
        if any(abs(initial[key] - reference[key]) > absolute for key in S0_TERMS):
            errors.append("minimize S0 start differs from the independent component reference")
    if profile == "ferrum-s1":
        reference = COMPONENT_REFERENCES["score-ferrum-s1-components"]
        start_terms = {key: reference[key] for key in S0_TERMS}
        start_terms.update({key: reference[f"interaction_{key}"] for key in FERRUM_FEATURES})
        start_terms["reported_score"] = reference["ferrum_s1_score"]
        if any(abs(initial[key] - value) > absolute for key, value in start_terms.items()):
            errors.append("minimize S1 start differs from the independent component reference")
        moved = row.get("max_atom_displacement_angstrom")
        if not finite_number(moved) or moved <= 0.001:
            errors.append("minimize S1 replay lacks a moved ligand")

    expected = {
        "schema_version": "fd-minimize-v1" if analytic else "fd-minimize-direct-v1",
        "initial_evaluation": "cpu-molecular-value-gradient" if analytic else "included-in-local-budget",
        "initial_joint_evaluations": int(analytic),
        "local_limit": MINIMIZE_BUDGET,
    }
    if any(type(minimum.get(key)) is not type(value) or minimum[key] != value
           for key, value in expected.items()):
        errors.append("minimize initial work or budget differs from the case policy")
    local, iterations, total = (minimum.get(key) for key in
                                ("local_joint_evaluations", "local_iterations", "total_evaluations"))
    termination = minimum.get("termination")
    if (not all(type(value) is int for value in (local, iterations, total))
            or local != (7 if analytic else MINIMIZE_BUDGET)
            or iterations != 1
            or total != local + int(analytic)
            or termination != "maximum-evaluations"):
        errors.append("minimize termination or evaluation accounting disagrees")
    hashes = minimum.get("artifact_sha256")
    if (not isinstance(hashes, dict) or hashes.keys() != {"manifest.json", "poses.pdbqt", "poses.sdf"}
            or not all(isinstance(v, str) and len(v) == 64 and set(v) <= set("0123456789abcdef")
                       for v in hashes.values())):
        errors.append("missing or invalid minimize artifact hashes")
    return errors


def row_errors(row, artifact, ptx, gpu_available, cpu_only):
    missing = FIELDS - row.keys()
    if missing:
        return ["missing fields " + ", ".join(sorted(missing))]
    errors = []
    case = CASES.get(row["row_id"])
    if case:
        for key, expected in case.policy().items():
            if row[key] != expected:
                errors.append(f"{key} differs from the case policy")
    elif not (row["row_id"].startswith("optional-") and row["expected_gate"] == "optional"):
        errors.append("unknown row ID or undeclared required case")

    for key in ("operation", "profile", "objective_mode", "search_or_optimizer"):
        if not isinstance(row[key], str) or not row[key].strip():
            errors.append(f"invalid {key}")
    status, backend = row["status"], row["backend"]
    if status not in ("passed", "failed", "skipped", "not_run"):
        errors.append("invalid status")
    if backend not in ("cpu", "cuda"):
        errors.append("invalid backend")
    if row["artifact_digest"] != artifact:
        errors.append("artifact digest mismatch")
    if row["ptx_sha256"] != (ptx if backend == "cuda" else None):
        errors.append("PTX provenance mismatch")
    unrun_gpu = cpu_only and backend == "cuda" and status == "not_run"
    if status == "not_run" and not unrun_gpu:
        errors.append("not_run requires an explicit CPU-only run and a GPU case")
    if row["expected_gate"] != "optional" and status != "passed" and not unrun_gpu:
        errors.append("required case did not pass")
    if row["device_evaluated"] is not (backend == "cuda" and not unrun_gpu):
        errors.append("device evidence inconsistent with backend or execution status")
    if status == "skipped" and row["device_evaluated"] is True:
        errors.append("skipped row claims device work")
    if backend == "cuda" and not unrun_gpu and gpu_available is not True:
        errors.append("live device unavailable")
    tol = row["tolerances"]
    error = row["observed_error"]
    if not isinstance(tol, dict) or tol.keys() != {"absolute"} or not nonnegative(tol["absolute"]):
        errors.append("invalid absolute tolerance")
    elif status == "passed" and (not nonnegative(error) or error > tol["absolute"]):
        errors.append("missing, invalid or out-of-tolerance observed error")
    if status in ("not_run", "skipped") and error is not None:
        errors.append("unexecuted row contains a measurement")
    if status == "failed" and error is not None and not nonnegative(error):
        errors.append("invalid failed-row measurement")
    if case and status == "passed":
        reference = COMPONENT_REFERENCES.get(row["row_id"])
        if reference is not None:
            errors.extend(component_errors(row, case, reference))
        if row["row_id"] == "cuda-ad4-grid-minimize":
            work = row.get("ad4_grid_work")
            if (not isinstance(work, dict) or work.keys() != AD4_GRID_WORK.keys()
                    or any(type(work[key]) is not type(value) or work[key] != value
                           for key, value in AD4_GRID_WORK.items())):
                errors.append("CUDA AD4 grid minimization work or source differs from the case policy")
        elif case.operation == "minimize":
            errors.extend(minimum_errors(row, case))
        if case.profile == "ferrum-s1":
            if any(row.get(key) != value for key, value in S1_PROVENANCE.items()):
                errors.append("S1 profile or declared feature provenance differs from the case policy")
            if case.operation == "score-gradient":
                errors.extend(s1_gradient_errors(row, case.absolute))
    return errors


def validate(data, artifact, ptx, cpu_only):
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA:
        raise ValueError(f"input requires schema_version {SCHEMA}")
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("rows must be an array")
    available = data.get("hardware_available")
    errors = []
    if "hardware_available" not in data or (available is not None and type(available) is not bool):
        errors.append("hardware_available must be a boolean or null")
    if not cpu_only and available is not True:
        errors.append("full qualification requires live GPU hardware")
    if not cpu_only and "suite_exit_code" not in data:
        errors.append("full qualification requires suite_exit_code == 0")
    elif "suite_exit_code" in data and (type(data["suite_exit_code"]) is not int or data["suite_exit_code"] != 0):
        errors.append("test process did not exit successfully")
    device = data.get("cuda_execution")
    if not cpu_only and device is None:
        errors.append("full qualification requires a CUDA execution record")
    elif device is not None:
        if not isinstance(device, dict) or available is not True:
            errors.append("CUDA execution record requires observed hardware")
        else:
            if device.get("ptx_sha256") != ptx or device.get("ptx_source") != "rust-bundled":
                errors.append("CUDA execution record has different PTX provenance")
            if not all(nonnegative(device.get(k)) and device[k] > 0
                       for k in ("kernel_ms", "batches_executed", "driver_version")):
                errors.append("CUDA execution record lacks driver or positive kernel work")
            if not isinstance(device.get("device_name"), str) or not device["device_name"].strip():
                errors.append("CUDA execution record lacks a device name")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("row_id"), str) or not row["row_id"].strip():
            errors.append(f"row {index} has no valid row_id")
            continue
        key = row["row_id"]
        if key in seen:
            errors.append(f"duplicate row ID {key}")
        seen.add(key)
        errors.extend(f"{key}: {msg}" for msg in row_errors(row, artifact, ptx, available, cpu_only))
    errors.extend(f"missing row ID {key}" for key in sorted(CASES.keys() - seen))
    qualification = "cpu_only_not_gpu_qualified" if cpu_only else "live_gpu_qualified"
    report = dict(schema_version=SCHEMA, qualification="rejected" if errors else qualification,
                  hardware_available=available, expected_artifact_digest=artifact,
                  expected_ptx_sha256=ptx, rows=rows, errors=errors)
    if "cuda_execution" in data:
        report["cuda_execution"] = data["cuda_execution"]
    if "suite_exit_code" in data:
        report["suite_exit_code"] = data["suite_exit_code"]
    return report


def collect(artifact_path, ptx, cpu_only, runner=None, pin_artifact=False):
    artifact_path = artifact_path.resolve()
    initial = sha256(artifact_path) if pin_artifact else None
    if runner is not None:
        cmd = [str(runner.resolve())]
    else:
        cmd = ["cargo", "test", "-p", "fd-cli", "--test", "ws26_conformance", "--release",
               "--locked", "--offline"]
        target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
        if pin_artifact and artifact_path == (target / "release/ferrumdock").resolve():
            # Cargo builds the CLI alongside integration tests. Protect a pinned
            # candidate at Cargo's own output path from being rebuilt in place.
            cmd += ["--target-dir", str(target / "ws26-runner")]
        cmd.append("--")
    cmd.append("--test-threads=1")
    if not cpu_only:
        cmd.append("--include-ignored")
    with tempfile.TemporaryDirectory(prefix="ws26-evidence-") as scratch:
        result = subprocess.run(cmd, cwd=ROOT, stdout=sys.stderr, check=False,
                                env={**os.environ, "FD_WS26_EVIDENCE_DIR": scratch,
                                     "FD_WS26_ARTIFACT": str(artifact_path), "FD_WS26_SOURCE_ROOT": str(ROOT)})
        artifact = sha256(artifact_path)
        if initial is not None and artifact != initial:
            raise ValueError("trusted executable changed during conformance execution")
        rows = []
        for path in sorted(Path(scratch).glob("*.json")):
            measurement = read_json(path)
            if not isinstance(measurement, dict):
                raise ValueError(f"measurement {path.name} must be a JSON object")
            key = measurement.get("row_id")
            if key != path.stem or key not in CASES:
                raise ValueError(f"unexpected measurement {path.name}")
            policy = CASES[key].policy()
            if any(k in policy or k == "status" for k in measurement if k != "row_id"):
                raise ValueError(f"measurement {path.name} collides with reserved policy fields")
            rows.append(dict(**policy, status="passed", **measurement))
        manifest = Path(scratch) / "device.manifest"
        device = read_json(manifest)["cuda_execution"] if manifest.exists() else None
        if cpu_only:
            for key, case in CASES.items():
                if case.backend == "cuda":
                    rows.append(dict(**case.policy(), row_id=key, status="not_run",
                                     artifact_digest=artifact, ptx_sha256=ptx,
                                     observed_error=None, device_evaluated=False))
    # A successful GPU test attests to actual device work. A failed or missing
    # test supplies no hardware observation, even on a machine with a GPU.
    available = True if any(row["device_evaluated"] is True for row in rows) else None
    return dict(schema_version=SCHEMA, rows=rows, hardware_available=available,
                suite_exit_code=result.returncode, cuda_execution=device)


def markdown(report):
    lines = ["# WS26 conformance", "", f"Qualification: {report['qualification']}", ""]
    if "expected_artifact_digest" in report:
        lines.extend([f"Executable SHA-256: `{report['expected_artifact_digest']}`",
                      f"Bundled PTX SHA-256: `{report['expected_ptx_sha256']}`", ""])
    columns = ("row_id", "operation", "profile", "objective_mode", "backend", "search_or_optimizer",
               "expected_gate", "status", "tolerances", "observed_error", "device_evaluated")
    lines.extend([" | ".join(columns), " | ".join("---" for _ in columns)])
    for row in report.get("rows", []):
        if isinstance(row, dict):
            lines.append(" | ".join(str(row.get(key)).replace("|", "\\|").replace("\n", " ")
                                    for key in columns))
    lines.extend(["", *(f"- {error}" for error in report["errors"])])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="validate a versioned JSON evidence matrix")
    mode.add_argument("--run", action="store_true", help="collect evidence from the release Rust tests")
    mode.add_argument("--self-test", action="store_true")
    lane = parser.add_mutually_exclusive_group()
    lane.add_argument("--allow-gpu-not-run", action="store_true", help="CPU CI only")
    lane.add_argument("--require-gpu", action="store_true", help="require actual GPU rows (default)")
    raw_target = os.environ.get("CARGO_TARGET_DIR")
    target = (ROOT / raw_target) if raw_target else (ROOT / "target")
    parser.add_argument("--artifact", type=Path,
                        help="trusted ferrumdock executable to exercise and hash (default target/release/ferrumdock)")
    parser.add_argument("--test-runner", type=Path,
                        help="prebuilt ws26_conformance test executable for a host without Cargo; use with --run --artifact")
    parser.add_argument("--release-matrix", action="store_true",
                        help="include all advertised operations and their scoped qualification gaps")
    parser.add_argument("--cuda-blocker", help="record why CUDA cases were unavailable in the CPU release matrix")
    parser.add_argument("--out", type=Path, help=".md or .json report (default JSON to stdout)")
    args = parser.parse_args(argv)
    pin_artifact = args.artifact is not None
    if args.test_runner and (not pin_artifact or not args.run):
        parser.error("--test-runner requires --run and --artifact")
    args.artifact = args.artifact or target / "release/ferrumdock"
    if args.self_test:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "benchmarks/tests"), "test_conformance_gate.py")
        return int(suite.countTestCases() == 0 or not unittest.TextTestRunner().run(suite).wasSuccessful())
    if args.out:
        if args.out.suffix.lower() not in (".md", ".json"):
            parser.error("--out requires a .json or .md filename")
        if args.out.resolve() in {p.resolve() for p in (args.input, args.artifact, args.test_runner, BUNDLE) if p}:
            parser.error("--out must be distinct from evidence inputs")
    if args.cuda_blocker and not (args.release_matrix and args.allow_gpu_not_run):
        parser.error("--cuda-blocker requires --release-matrix --allow-gpu-not-run")
    if args.release_matrix:
        import release_matrix
        from ops_qualification import kernel_identity

        if args.out and args.out.resolve() == release_matrix.EVIDENCE.resolve():
            parser.error("--out must be distinct from evidence inputs")

    try:
        manifest_data = read_json(BUNDLE)
        ptx_file = bundle_ptx_path(manifest_data)
        if args.out and args.out.resolve() == ptx_file.resolve():
            parser.error("--out must be distinct from evidence inputs")
        ptx = bundle_sha()
        data = collect(args.artifact, ptx, args.allow_gpu_not_run, args.test_runner, pin_artifact) if args.run else read_json(args.input)
        report = validate(data, sha256(args.artifact), ptx, args.allow_gpu_not_run)
        if args.release_matrix:
            if kernel_identity(ROOT) != (manifest_data["source_sha256"], ptx):
                raise ValueError("kernel identity changed while gathering capability evidence")
            report = release_matrix.collect(args.artifact.resolve(), ROOT, report, manifest_data,
                                            read_json, CASES, args.cuda_blocker)
            if sha256(args.artifact) != report["identity"]["artifact_sha256"]:
                raise ValueError("trusted executable changed while gathering capability evidence")
    except (OSError, ValueError, TypeError, RecursionError, KeyError, subprocess.CalledProcessError) as exc:
        schema = release_matrix.SCHEMA if args.release_matrix else SCHEMA
        report = dict(schema_version=schema, qualification="rejected", errors=[str(exc)], rows=[])
    renderer = release_matrix.markdown if args.release_matrix else markdown
    output = (renderer(report) if args.out and args.out.suffix.lower() == ".md"
              else json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return int(bool(report.get("errors", report.get("conformance", {}).get("errors", [])))
               or (args.release_matrix and not args.allow_gpu_not_run
                   and report["qualification"] != "complete"))


if __name__ == "__main__":
    sys.exit(main())
