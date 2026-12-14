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
SOURCE_SCHEMA = "fd-posebusters-v2-source-v1"
SOURCE_STATUSES = ("indexed", "missing_source")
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


def _nonempty_str(value):
    return isinstance(value, str) and bool(value)


def _reasons(cell, target, name):
    """Distinct reason labels from `reason` (string) or a `reasons` mapping/list.

    A mapping value is either the flag `True` (label = key) or a non-empty
    string (label = "key: value"); anything else is malformed, not a reason.
    Identical labels are counted once per stage and target, first-seen order.
    """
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
            if not _nonempty_str(key):
                raise ValueError(f"{target}: {name} reasons key must be a "
                                 "non-empty string")
            if val is True:
                out.append(key)
            elif _nonempty_str(val):
                out.append(f"{key}: {val}")
            else:
                raise ValueError(f"{target}: {name} reasons[{key!r}] must be "
                                 "true or a non-empty string")
    elif isinstance(extra, list):
        for val in extra:
            if not _nonempty_str(val):
                raise ValueError(f"{target}: {name} reasons list labels must "
                                 "be non-empty strings")
            out.append(val)
    elif extra is not None:
        raise ValueError(f"{target}: {name} reasons must be a mapping or list")
    return list(dict.fromkeys(out))


def _stage(row, name, target):
    cell = row.get(name)
    if not isinstance(cell, dict) or cell.get("status") not in STATUSES:
        raise ValueError(f"{target}: invalid {name} stage status")
    why = _reasons(cell, target, name)
    if cell["status"] == "pass":
        if why:
            raise ValueError(f"{target}: {name} pass carries failure reasons")
        return "pass", []
    return cell["status"], why or ["unspecified"]


def _hetero(row, target):
    cell = row.get("hetero")
    if not isinstance(cell, dict):
        raise ValueError(f"{target}: missing hetero group counts")
    out = {}
    for code in sorted(cell):
        item = cell[code]
        if not _nonempty_str(code) or not isinstance(item, dict):
            raise ValueError(f"{target}: invalid hetero entry {code!r}")
        entry = {}
        for field in HETERO_FIELDS:
            count = item.get(field)
            low = 1 if field == "groups" else 0
            if type(count) is not int or count < low:
                raise ValueError(f"{target}: invalid hetero {field} for {code!r}")
            entry[field] = count
        shell = entry["in_shell"] + entry["outside_shell"] + entry["unknown_box"]
        if shell > entry["groups"]:
            raise ValueError(f"{target}: hetero {code!r} shell counts exceed groups")
        if shell != entry["groups"]:
            raise ValueError(
                f"{target}: hetero {code!r} shell counts do not partition groups")
        out[code] = entry
    return out


def _is_sha(value):
    return isinstance(value, str) and SHA_RE.fullmatch(value) is not None


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"source manifest has duplicate JSON key {key!r}")
        out[key] = value
    return out


def load_source(path):
    """Return (sha256, parsed object) computed from one read of the bytes."""
    raw = Path(path).read_bytes()
    return (hashlib.sha256(raw).hexdigest(),
            json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object))


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _check_pins(diag, source_path, expected, manifest):
    for key in PINS:
        if not _is_sha(diag.get(key)):
            raise ValueError(f"missing or malformed {key}")
    digest, parsed = load_source(source_path)
    if diag["source_manifest_sha256"] != digest:
        raise ValueError("source manifest digest does not match diagnostics pin")
    try:
        same = _canonical(manifest) == _canonical(parsed)
    except (TypeError, ValueError):
        same = False
    if not same:
        raise ValueError("source manifest contents do not match the pinned bytes")
    if not isinstance(expected, dict):
        raise ValueError("expected digests must be a mapping")
    for key, value in expected.items():
        if key not in PINS:
            raise ValueError(f"unknown expected digest {key!r}")
        if value is None:
            continue
        if not _is_sha(value):
            raise ValueError(f"malformed expected {key}")
        if diag[key] != value:
            raise ValueError(f"{key} does not match the expected digest")
    return parsed


def _strict_count(value):
    return type(value) is int and value >= 0


def _source_ids(manifest):
    """Target IDs plus per-target `source_status` when supplied.

    Only fields actually present are checked: schema, row source_status,
    roster.count, summary.planned and summary.indexed (indexed only when every
    row supplies source_status). A target-only manifest stays valid.
    """
    if not isinstance(manifest, dict):
        raise ValueError("source manifest must be a JSON object")
    if "schema" in manifest and manifest["schema"] != SOURCE_SCHEMA:
        raise ValueError(f"source manifest schema must be {SOURCE_SCHEMA}")
    rows = manifest.get("targets")
    if not isinstance(rows, list):
        raise ValueError("source manifest targets must be a list")
    ids, status = [], {}
    for row in rows:
        tid = row.get("target_id") if isinstance(row, dict) else None
        if not _nonempty_str(tid):
            raise ValueError("source manifest target_id must be a non-empty string")
        ids.append(tid)
        if "source_status" in row:
            if row["source_status"] not in SOURCE_STATUSES:
                raise ValueError(f"{tid}: invalid source_status")
            status[tid] = row["source_status"]
    if len(set(ids)) != len(ids):
        raise ValueError("source manifest has duplicate targets")
    checks = []
    for section, key in (("roster", "count"), ("summary", "planned")):
        if section in manifest:
            checks.append((section, key, len(ids)))
    if "summary" in manifest and len(status) == len(ids):
        checks.append(("summary", "indexed",
                       sum(v == "indexed" for v in status.values())))
    for section, key, want in checks:
        block = manifest.get(section)
        if not isinstance(block, dict):
            raise ValueError(f"source manifest {section} must be an object")
        if key not in block:
            continue
        if not _strict_count(block[key]) or block[key] != want:
            raise ValueError(
                f"source manifest {section}.{key} does not match target rows")
    return ids, status


def build_report(diag, manifest, source_path, expected=None):
    if not isinstance(diag, dict) or diag.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    manifest = _check_pins(diag, source_path,
                           {} if expected is None else expected, manifest)
    ids, source_status = _source_ids(manifest)
    rows = diag.get("targets")
    if not isinstance(rows, list):
        raise ValueError("diagnostics targets must be a list")
    seen, dup = {}, set()
    for row in rows:
        tid = row.get("target_id") if isinstance(row, dict) else None
        if not _nonempty_str(tid):
            raise ValueError("diagnostics target_id must be a non-empty string")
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

    count = diag.get("count")
    if type(count) is not int or count != len(rows):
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
        if joined == "prepared" and stage_of is not None:
            raise ValueError(f"{tid}: prepared joined_status has a failure stage")
        if tid in source_status and \
                (source_status[tid] == "missing_source") != (joined == "missing_source"):
            raise ValueError(
                f"{tid}: source_status {source_status[tid]} contradicts "
                f"joined_status {joined}")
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
    _, manifest = load_source(args.source_manifest)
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
