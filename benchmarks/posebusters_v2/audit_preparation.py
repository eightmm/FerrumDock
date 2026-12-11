"""Aggregate PoseBusters v2 independent preparation-stage receipts.

Read-only metadata report: consumes terminal stage receipts already gathered
elsewhere. It reads no structures, runs no docking or chemistry, performs no
download, and never treats an omitted target as admitted. Tentative upper
bounds assume only that one stage clears; they are not admission evidence.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re

SCHEMA = "fd-pb2-stage-diagnostics-v1"
REPORT_SCHEMA = "fd-pb2-stage-audit-v2"
STAGES = ("identity", "ligand", "receptor")
STATUSES = ("pass", "fail", "blocked", "timeout")
JOINED_STATUSES = ("prepared", "prep_failed", "missing_source")
HETERO_FIELDS = ("groups", "in_shell", "outside_shell", "unknown_box")
SHA_RE = re.compile(r"[0-9a-f]{64}")
PINS = ("source_manifest_sha256", "joint_prep_manifest_sha256", "binary_sha256")
NOTE = ("hetero counts are observed candidate groups by shell position only; "
        "they are not chemistry admission or eligibility, and an omitted "
        "target is never treated as admitted")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reasons(cell, target, name):
    """Reason labels from `reason` (string) or a `reasons` mapping/list."""
    out = []
    reason = cell.get("reason")
    if reason is not None:
        if not isinstance(reason, str):
            raise ValueError(f"{target}: {name} reason must be a string")
        if reason:
            out.append(reason)
    extra = cell.get("reasons")
    if isinstance(extra, dict):
        for key in sorted(extra):
            val = extra[key]
            out.append(f"{key}: {val}" if isinstance(val, str) and val else str(key))
    elif isinstance(extra, list):
        out.extend(str(v) for v in extra)
    elif extra is not None:
        raise ValueError(f"{target}: {name} reasons must be a mapping or list")
    return out or ["unspecified"]


def _stage(row, name, target):
    cell = row.get(name)
    if not isinstance(cell, dict) or cell.get("status") not in STATUSES:
        raise ValueError(f"{target}: invalid {name} stage status")
    if cell["status"] == "pass":
        return "pass", []
    return cell["status"], _reasons(cell, target, name)


def _hetero(row, target):
    cell = row.get("hetero")
    if not isinstance(cell, dict):
        raise ValueError(f"{target}: missing hetero group counts")
    out = {}
    for code in sorted(cell):
        item = cell[code]
        if not isinstance(item, dict):
            raise ValueError(f"{target}: invalid hetero entry {code!r}")
        entry = {}
        for field in HETERO_FIELDS:
            count = item.get(field)
            if type(count) is not int or count < 0:
                raise ValueError(f"{target}: invalid hetero {field} for {code!r}")
            entry[field] = count
        if entry["in_shell"] + entry["outside_shell"] + entry["unknown_box"] \
                > entry["groups"]:
            raise ValueError(f"{target}: hetero {code!r} shell counts exceed groups")
        out[code] = entry
    return out


def _check_pins(diag, source_path, expected):
    for key in PINS:
        if not SHA_RE.fullmatch(str(diag.get(key, ""))):
            raise ValueError(f"missing or malformed {key}")
    if diag["source_manifest_sha256"] != sha256_file(source_path):
        raise ValueError("source manifest digest does not match diagnostics pin")
    for key, value in expected.items():
        if value is not None and diag[key] != value:
            raise ValueError(f"{key} does not match the expected digest")


def build_report(diag, manifest, source_path, expected=None):
    if diag.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    _check_pins(diag, source_path, expected or {})
    ids = [row["target_id"] for row in manifest["targets"]]
    if len(set(ids)) != len(ids):
        raise ValueError("source manifest has duplicate targets")
    rows = diag.get("targets")
    if not isinstance(rows, list):
        raise ValueError("diagnostics targets must be a list")
    seen, dup = {}, set()
    for row in rows:
        tid = row.get("target_id") if isinstance(row, dict) else None
        if tid in seen:
            dup.add(tid)
        seen[tid] = row
    idset = set(ids)
    unknown = sorted(str(t) for t in seen if t not in idset)
    absent = [t for t in ids if t not in seen]
    if dup or unknown or absent:
        raise ValueError(
            "target rows do not match the frozen source manifest: "
            f"duplicate={sorted(map(str, dup))} unknown={unknown} absent={absent}")

    if diag.get("count") != len(rows):
        raise ValueError("diagnostics count does not match target rows")
    targets = []
    stage_status = {s: Counter() for s in STAGES}
    reasons = {s: Counter() for s in STAGES}
    primary = Counter()
    joined_stage = Counter()
    hetero_codes = {}
    for tid in sorted(ids):
        row = seen[tid]
        blocked, detail = [], {}
        for stage in STAGES:
            status, why = _stage(row, stage, tid)
            stage_status[stage][status] += 1
            if status != "pass":
                blocked.append(stage)
                detail[stage] = {"status": status, "reasons": why}
                for label in why:
                    reasons[stage][label] += 1
        if blocked:
            first = blocked[0]
            for label in detail[first]["reasons"]:
                primary[f"{first}: {label}"] += 1
        joined = row.get("joined_status")
        if joined not in JOINED_STATUSES:
            raise ValueError(f"{tid}: invalid joined_status")
        stage_of = row.get("joined_stage")
        if stage_of is not None and not isinstance(stage_of, str):
            raise ValueError(f"{tid}: joined_stage must be a string or null")
        if stage_of is not None:
            joined_stage[stage_of] += 1
        hetero = _hetero(row, tid)
        totals = {f: sum(e[f] for e in hetero.values()) for f in HETERO_FIELDS}
        for code, entry in hetero.items():
            agg = hetero_codes.setdefault(
                code, {**{f: 0 for f in HETERO_FIELDS}, "targets": 0})
            agg["targets"] += 1
            for f in HETERO_FIELDS:
                agg[f] += entry[f]
        targets.append({
            "target_id": tid, "blocked_stages": blocked, "stages": detail,
            "joined_status": joined, "joined_stage": stage_of,
            "hetero": hetero, "hetero_totals": totals})

    total = len(targets)
    clear = sum(not t["blocked_stages"] for t in targets)
    marginal = {s: sum(s in t["blocked_stages"] for t in targets) for s in STAGES}
    sole = {s: sum(t["blocked_stages"] == [s] for t in targets) for s in STAGES}
    intersections = {"none": clear}
    for size in range(1, len(STAGES) + 1):
        for combo in itertools.combinations(STAGES, size):
            intersections["+".join(combo)] = sum(
                t["blocked_stages"] == list(combo) for t in targets)
    joint_cross = Counter(
        f"stages_{'clear' if not t['blocked_stages'] else 'blocked'}"
        f"/joined_{t['joined_status']}" for t in targets)
    return {
        "schema": REPORT_SCHEMA, "input_schema": SCHEMA,
        "pins": {k: diag[k] for k in PINS},
        "note": NOTE,
        "counts": {
            "targets": total, "stages_clear": clear,
            "stages_blocked": total - clear,
            "blocked_by_stage": marginal,
            "stage_status": {s: dict(sorted(c.items()))
                             for s, c in stage_status.items()},
            "exact_blocker_sets": intersections,
            "joined_status": dict(sorted(Counter(
                t["joined_status"] for t in targets).items())),
            "joined_stage": dict(sorted(joined_stage.items())),
            "joint_vs_stages": dict(sorted(joint_cross.items()))},
        "independent_primary_blockers": sole,
        "tentative_upper_bounds": {
            "scope": "stage-clear count if only the named stage were cleared; "
                     "not admission and ignores joined_status",
            "if_cleared": {s: clear + sole[s] for s in STAGES}},
        "reasons": {s: dict(sorted(c.items())) for s, c in reasons.items()},
        "first_blocker_reasons": dict(sorted(primary.items())),
        "hetero_by_code": dict(sorted(hetero_codes.items())),
        "hetero_totals": {f: sum(t["hetero_totals"][f] for t in targets)
                          for f in HETERO_FIELDS},
        "targets": targets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--joint-prep-manifest-sha256")
    parser.add_argument("--binary-sha256")
    parser.add_argument("--out", type=Path,
                        help="exclusive-create JSON path; default stdout")
    args = parser.parse_args()
    diag = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    report = build_report(diag, manifest, args.source_manifest, {
        "joint_prep_manifest_sha256": args.joint_prep_manifest_sha256,
        "binary_sha256": args.binary_sha256})
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
