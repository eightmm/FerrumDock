"""Project WS26 results onto the exact executable's advertised command surface."""

import json
from pathlib import Path
import re
import subprocess


SCHEMA = "fd-release-evidence-v1"
SCOPES = {
    "": "prepared",
    " (single-seed host MC with opt00)": "host-mc-opt00",
    " (grid search with declared CPU direct ranking)": "grid-with-cpu-direct-ranking",
}
OPERATION = re.compile(r"(.+) (cpu|cuda) (direct|grid) — ([a-z0-9-]+(?:, [a-z0-9-]+)*)(.*)")
EVIDENCE = Path(__file__).with_name("release_evidence.json")
COMMAND = re.compile(r"^  ferrumdock ([a-z][a-z-]*)\b", re.M)

# These CLI entry points have separate input or output contracts from the
# prepared-operation resolver. Their build admission comes from top-level help.
VARIANTS = (
    ("score-complex", "native", "cpu", "direct", "vina"),
    ("score-complex", "native", "cpu", "direct", "vinardo"),
    ("score-complex", "imported-autogrid4", "cpu", "grid", "ad4"),
    ("dock", "pocket-set", "cpu", "grid", "vina"),
    ("dock", "prepared-offline-smoke", "cpu", "grid", "vina"),
    ("ferrum-s0", "fd-cuda-library-local-opt00", "cuda", "direct", "ferrum-s0"),
    ("ferrum-s0", "fd-cuda-library-resident-csa", "cuda", "direct", "ferrum-s0"),
    ("ferrum-s0", "fd-cuda-library-resident-lga", "cuda", "direct", "ferrum-s0"),
    ("ad4", "fd-cuda-library-imported-maps", "cuda", "grid", "ad4"),
    ("dock", "mixed-profile-parquet", "cpu", "grid", "vina"),
    ("dock", "mixed-profile-parquet", "cpu", "grid", "vinardo"),
    ("screen", "failure-integrity", "cpu", None, None),
    ("dock", "parquet-preview-1", "cpu", "grid", "vina"),
    ("dock", "parquet-preview-1", "cpu", "grid", "vinardo"),
    ("dock", "parquet-preview-1", "cuda", "grid", "vina"),
    ("dock", "parquet-preview-1", "cuda", "grid", "vinardo"),
    ("ensemble", "receptor-sharded", "cuda", "grid", "vina"),
    ("screen", "merge-shards", None, None, None),
    ("screen", "physical-multi-device", "cuda", "grid", "vina"),
    ("screen", "physical-multi-device", "cuda", "grid", "vinardo"),
    ("doctor", "discovery", "cpu", None, None),
    ("doctor", "discovery", "cuda", None, None),
    ("doctor", "pair-smoke", "cuda", None, "vina"),
    ("plan", "dry-run", "cpu", None, "vina"),
    ("plan", "dry-run", "cpu", None, "vinardo"),
    ("plan", "dry-run", "cuda", None, "vina"),
    ("plan", "dry-run", "cuda", None, "vinardo"),
    ("score-pair", "analytic-pair", "cpu", "direct", "vina"),
    ("score-pair", "analytic-pair", "cpu", "direct", "ad4"),
    *(
        ("ensemble", policy, backend, "grid", "vina")
        for policy in ("equal", "adaptive")
        for backend in ("cpu", "cuda")
    ),
    *(
        ("screen", "journal-resume", backend, "grid", profile)
        for backend in ("cpu", "cuda")
        for profile in ("vina", "vinardo")
    ),
    *(
        (operation, execution, "cuda", "grid", profile)
        for operation in ("dock", "screen")
        for execution in ("host-mc", "resident-mc")
        for profile in ("vina", "vinardo")
    ),
    *(
        (operation, f"cpu-{method}-direct-refinement", backend, "grid", profile)
        for operation in ("dock", "screen")
        for method in ("rescore", "minimize")
        for backend in ("cpu", "cuda")
        for profile in ("vina", "vinardo")
    ),
    *(
        ("dock", scope, "cuda", "grid", profile)
        for scope in ("resident-csa", "resident-lga")
        for profile in ("vina", "vinardo")
    ),
    *(
        ("dock", f"cpu-{method}-{scorer}-refinement", backend, "grid", profile)
        for method in ("rescore", "minimize")
        for scorer in ("ferrum-s0", "ferrum-s1", "ferrum-s2")
        for backend in ("cpu", "cuda")
        for profile in ("vina", "vinardo")
    ),
)


def row(operation, scope, backend=None, mode=None, profile=None):
    return dict(operation=operation, scope=scope, requested_backend=backend,
                objective_mode=mode, profile=profile)


def identity(item):
    return tuple(item[field] for field in
                 ("operation", "scope", "requested_backend", "objective_mode", "profile"))


def admission(doctor, help_text):
    if (doctor.get("schema") != "fd-doctor-v1" or doctor.get("discovery") != "not_probed"
            or doctor.get("module_load") != "not_probed" or doctor.get("pair_smoke") != "not_run"):
        raise ValueError("expected a driver-independent doctor CPU report")
    rows = []
    for description in doctor["build_operations"]:
        match = OPERATION.fullmatch(description)
        if match is None or match[5] not in SCOPES:
            raise ValueError(f"unrecognized doctor build operation {description!r}")
        operation, backend, mode, profiles, scope = match.groups()
        rows.extend(row(operation, SCOPES[scope], backend, mode, profile)
                    for profile in profiles.split(", "))

    commands = set(COMMAND.findall(help_text))
    rows.extend(row(*item) for item in VARIANTS
                if (item[0] in commands or (item[0] == "ensemble" and "dock" in commands)
                    or item[1].startswith("fd-cuda-library-"))
                and (item[2] != "cuda" or doctor["cuda_compiled"]))
    rows.extend(row(command, "command") for command in sorted(commands)
                if not any(item["operation"] == command for item in rows))
    keys = [identity(item) for item in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate release evidence identity")
    return rows


def conformance_identity(case):
    operation = case["operation"]
    mode = case["objective_mode"]
    backend = case["backend"]
    profile = case["profile"]
    if operation == "status":
        return identity(row("status", "command"))
    if operation == "failure-handling":
        return identity(row("screen", "failure-integrity", "cpu"))
    if operation == "score-gradient" and profile == "ferrum-s1":
        operation = "score-complex"
    if mode == "imported-autogrid4":
        return identity(row(operation, mode, backend, "grid", profile))
    if operation == "ensemble":
        return identity(row(operation, "grid-with-cpu-direct-ranking", backend, "grid", profile))
    return identity(row(operation, "prepared", backend, mode, profile))


def project(doctor, help_text, ws26, checkout_revision, bundle, catalog, case_policies, cuda_blocker=None):
    if doctor["ptx"]["sha256"] != ws26["expected_ptx_sha256"]:
        raise ValueError("executable doctor PTX differs from the WS26 bundle")
    if doctor.get("source_revision") not in (None, checkout_revision):
        raise ValueError("executable source revision differs from the WS26 checkout")
    rows = admission(doctor, help_text)
    historical_rows = {}
    for record in catalog["historical"]:
        for key in record["identities"]:
            historical_rows.setdefault(tuple(key), []).append(record["id"])
    records = catalog["historical"] + catalog["executable_smoke"]
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("duplicate release evidence catalog ID")
    exact_smoke = {}
    for record in catalog["executable_smoke"]:
        if (record["executable_sha256"] == ws26["expected_artifact_digest"]
                and record["ptx_sha256"] == ws26["expected_ptx_sha256"]
                and doctor.get("source_revision") in (None, record["source_revision"])):
            defect = record.get("defect")
            if defect is not None and (record["status"] != "passed-with-defect"
                                       or defect["status"] != "open"):
                raise ValueError("executable smoke defect requires an open pass-with-defect record")
            if record["status"] == "passed-with-defect" and defect is None:
                raise ValueError("executable smoke pass-with-defect record lacks an open defect")
            key = tuple(record["identity"])
            if key in exact_smoke:
                raise ValueError("duplicate executable smoke identity")
            exact_smoke[key] = record
    candidate_sources = {record["source_revision"] for record in exact_smoke.values()}
    if len(candidate_sources) > 1:
        raise ValueError("conflicting source revisions for the exact executable")

    conformance_rows = {}
    for case in ws26["rows"]:
        if not isinstance(case, dict):
            continue
        case_id = case.get("row_id")
        if isinstance(case_id, str) and case_id in case_policies and "status" in case:
            key = conformance_identity(case_policies[case_id].policy())
            conformance_rows.setdefault(key, []).append(case)
    errors_by_case = {error.split(":", 1)[0] for error in ws26["errors"]}
    for item in rows:
        key = identity(item)
        matched = conformance_rows.get(key, [])
        case_ids = [case["row_id"] for case in matched]
        outcomes = {case["status"] for case in matched}
        smoke = exact_smoke.get(key)
        status = "not_run"
        if smoke is not None:
            outcomes.add(smoke["status"])
            item["executable_smoke_case"] = smoke["id"]
            if defect := smoke.get("defect"):
                item["open_defect_id"] = defect["id"]
        if "failed" in outcomes:
            status = "failed"
        elif "skipped" in outcomes:
            status = "skipped"
        elif outcomes and outcomes <= {"passed", "passed-with-defect"}:
            if errors_by_case.intersection(case_ids):
                status = "failed"
            else:
                status = "passed-with-defect" if "passed-with-defect" in outcomes else "passed"
        if (status == "not_run" and item["requested_backend"] == "cuda"
                and item["scope"] != "dry-run" and cuda_blocker):
            status = "blocked"
            item["blocker"] = cuda_blocker
        item.update(build_admission=("library" if item["scope"].startswith("fd-cuda-library-")
                                     else "advertised"),
                    current_case_status=status,
                    historical_cases=historical_rows.get(identity(item), []),
                    actual_backend=(item["requested_backend"]
                                    if status in ("passed", "passed-with-defect") else None),
                    ws26_cases=case_ids)
    advertised = {identity(item) for item in rows}
    gaps = [
        row("score-complex", "imported-autogrid4", "cuda", "grid", "ad4"),
        row("score-complex", "prepared", "cuda", "direct", "ferrum-s1"),
        row("score-complex", "prepared", "cuda", "direct", "ferrum-s2"),
        row("minimize", "prepared", "cuda", "direct", "ferrum-s0"),
        row("dock", "prepared", "cuda", "grid", "ad4"),
    ]
    for item in gaps:
        if identity(item) not in advertised:
            rows.append(dict(item, build_admission="unsupported", current_case_status="unsupported",
                             actual_backend=None, ws26_cases=[], historical_cases=[]))
    return dict(schema_version=SCHEMA,
                qualification="rejected" if ws26["errors"] else "incomplete",
                identity=dict(checkout_revision=checkout_revision,
                              candidate_source_revision=next(iter(candidate_sources), None),
                              embedded_source_revision=doctor.get("source_revision"),
                              artifact_sha256=ws26["expected_artifact_digest"],
                              ptx=doctor["ptx"],
                              device_source_sha256=bundle["source_sha256"],
                              device_abi_sha256={name: digest for name, digest in
                                                 bundle["source_files"].items()
                                                 if name.endswith("abi.rs")}),
                conformance=ws26, rows=rows, historical_evidence=catalog["historical"],
                executable_smoke=list(exact_smoke.values()))


def collect(artifact, root, ws26, bundle, read_json, case_policies, cuda_blocker=None):
    doctor = json.loads(subprocess.check_output(
        [artifact, "doctor", "--backend", "cpu", "--json"], text=True))
    help_text = subprocess.check_output([artifact, "--help"], text=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    catalog = read_json(EVIDENCE)
    return project(doctor, help_text, ws26, revision, bundle, catalog, case_policies, cuda_blocker)


def markdown(report):
    lines = ["# Release capability evidence", "",
             f"Qualification: {report['qualification']}", ""]
    if "identity" in report:
        provenance = report["identity"]
        for key, value in provenance.items():
            if key == "checkout_revision" and provenance["candidate_source_revision"] is not None:
                continue
            lines.append(f"- {key}: `{json.dumps(value, sort_keys=True)}`")
        lines.extend(["", "Pass outcomes identify scoped cases for this artifact. A pass with a defect preserves the listed exclusion.",
                      "The JSON includes WS26 observations, device details and matching smoke receipts.", "",
                      "| Operation | Scope | Backend | Mode | Profile | Admission | Current outcome | Cases | Historical |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for item in report["rows"]:
            cases = item["ws26_cases"] + ([item["executable_smoke_case"]]
                                         if "executable_smoke_case" in item else [])
            display = [*identity(item), item["build_admission"], item["current_case_status"],
                       ", ".join(cases), ", ".join(item["historical_cases"])]
            lines.append("| " + " | ".join(value or "—" for value in display) + " |")
        for smoke in report["executable_smoke"]:
            lines.extend(["", f"**{smoke['id']}** — {smoke['scope']}"])
            if defect := smoke.get("defect"):
                lines.append(f"**{defect['id']}** ({defect['status']}) at `{defect['source']}`. "
                             f"{defect['detail']}")
        lines.extend(["", "## Historical evidence", ""])
        for record in report["historical_evidence"]:
            lines.append(f"- **{record['id']}** — {record['scope']} [Evidence]({record['reference']})")
        blockers = sorted({item["blocker"] for item in report["rows"] if "blocker" in item})
        lines.extend(["", *(f"- Blocked: {reason}" for reason in blockers)])
    errors = report.get("errors", report.get("conformance", {}).get("errors", []))
    lines.extend(["", *(f"- {error}" for error in errors)])
    return "\n".join(lines) + "\n"
