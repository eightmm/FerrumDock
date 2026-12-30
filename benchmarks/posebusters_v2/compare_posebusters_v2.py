#!/usr/bin/env python3
"""Paired target-level comparison of two PoseBusters v2 run receipts (#209 summary + records).

Reads existing ``fd-posebusters-v2-summary-v1`` summaries and their ``runs.jsonl.xz``
record files; never runs docking, reads structures, downloads, or writes unless
``--out`` is given.

The #209 runner publishes only *basenames* for the manifest and binary, so the inputs
that a summary names cannot be located from it: the shared frozen prepared manifest
(``--prepared-manifest``) and the frozen author roster bytes (``--expected-roster``)
are explicit inputs and are bound to every summary by exact SHA-256
(``manifest_sha256``; ``expected_roster.sha256``). Per modern receipt this verifies the
record file SHA-256, ``metrics_version``, ``run_scope == full_cohort``, binary SHA-256
presence, the frozen roster (parsed with ``freeze_sources.parse_roster``) against the
manifest ids, per-row prepared-artifact digests against the manifest, and that records
are exactly the manifest roster x summary seeds with no duplicates. Across receipts it
requires identical manifest bytes, roster, seeds, backend, scorer, ``opt00`` optimizer,
PoseBusters version, metrics version and scope. Failed rows (including ``input_failed``)
stay in the denominator as misses.

Arm/algorithm labels are *claimed*. *Observed* execution, raw per-row engine evaluations
and prepared-artifact/input digests come only from per-record fields. A validated
all-stage work cap and a validated arm identity are not available from these receipts
and are reported as such. The pairing is observational; no winner is declared. Two
legitimately different runs may share endpoint metrics; only an exact content replay is
refused.

``arms.*.time.search_median_s`` is the median over every reported ``search_seconds``,
including failed rows with a valid work receipt; the separate runner summary
(``arms.*.per_arm_summary.search_median_s``) uses completed rows only. Wall timing
(``wall_median_s``, ``wall_p90_s``) covers every row reporting ``wall_seconds``, failed
rows included, in both. ``work_match`` compares, per target x seed row of any status,
``total_evaluations``, else ``joint_evaluations + energy_only_evaluations``, else
historical ``evaluations``. A row with none of these is unknown, never zero, and either
``observed_*`` status needs a value for every row in both arms. Such a status neither
validates a work cap nor certifies the process.

Historical #209 summaries lack ``records_sha256``; they are accepted only with
``allow_historical=True`` and are flagged ``legacy`` / ``records_sha256_verified: false``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import lzma
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_posebusters_v2 as RUN  # noqa: E402
from freeze_sources import parse_roster  # noqa: E402

SUMMARY_SCHEMA = "fd-posebusters-v2-summary-v1"
MANIFEST_SCHEMA = "fd-posebusters-v2-prepared-v1"
METRICS_VERSION = "fd-posebusters-v2-metrics-v2"
REQUIRED_OPTIMIZER = "opt00"
EXPECTED_TARGETS = 308
EXPECTED_SEEDS = tuple(RUN.DEFAULT_SEEDS)
STRATA = ("0-2", "3-6", "7-12", "13+", "unknown")
BOOTSTRAP_SEED = 20261210
PREPARED_FILES = ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")
MEASURED_SYMMETRY_METHOD = "rdkit_chiral_substruct"
ENGINE_SCHEMAS = frozenset({"fd-dock-run-v1", "fd-ad4-dock-v1"})


class ReceiptError(ValueError):
    """A receipt failed a verification gate; the pair must not be compared."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---- single-receipt predicates (same-pose: Top-9 joint is computed per pose by the runner) ----
def _top1_joint(r: dict) -> bool:
    return (
        r.get("status") == "completed"
        and _symmetry_measured(r)
        and _is_num(r.get("top1_sym_rmsd"))
        and r["top1_sym_rmsd"] <= RUN.RMSD_THRESHOLD
        and r.get("top1_pb_valid") is True
    )


ENDPOINTS = {
    "top1_joint": _top1_joint,
    "top9_joint": lambda r: r.get("status") == "completed" and _symmetry_measured(r) and r.get("top9_joint") is True,
    "top1_sym_le_2": lambda r: r.get("status") == "completed"
    and _symmetry_measured(r)
    and _is_num(r.get("top1_sym_rmsd")) and r["top1_sym_rmsd"] <= RUN.RMSD_THRESHOLD,
    "top1_pb_valid": lambda r: r.get("status") == "completed" and r.get("top1_pb_valid") is True,
}


TERMINAL_STATUSES = frozenset(
    {"completed", "timeout", "dock_failed", "eval_failed", "input_failed", "prep_failed", "missing_source"}
)
PREP_ONLY_STATUSES = frozenset({"prep_failed", "missing_source"})
BACKENDS = frozenset({"cpu", "cuda"})
SCORINGS = frozenset({"vina", "vinardo", "ad4"})
_HEX64 = frozenset("0123456789abcdef")


def _is_hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX64


def _nonneg_finite(v) -> bool:
    return _is_num(v) and math.isfinite(v) and v >= 0


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _count_eq(v, expected: int) -> bool:
    return _is_count(v) and v == expected


def _count_map_eq(v, expected: dict[str, int]) -> bool:
    return (
        isinstance(v, dict)
        and all(isinstance(k, str) and _is_count(val) for k, val in v.items())
        and v == expected
    )


def _basename_only(v) -> bool:
    return isinstance(v, str) and v not in ("", ".", "..") and v == Path(v).name and "\\" not in v


def _declared_hashes(row: dict) -> dict:
    """Prepared-artifact digests a manifest row declares, filtered exactly as the runner does."""
    declared = row.get("prepared_sha256")
    declared = declared if isinstance(declared, dict) else {}
    return {name: declared[name] for name in PREPARED_FILES if _is_hex64(declared.get(name))}


def _symmetry_measured(r: dict) -> bool:
    return r.get("symmetry_method", MEASURED_SYMMETRY_METHOD) == MEASURED_SYMMETRY_METHOD


def _raw_evaluations(r: dict):
    """Raw engine evaluations of one row, or None. Not a validated all-stage work measure."""
    if _is_count(r.get("total_evaluations")):
        return r["total_evaluations"]
    if _is_count(r.get("joint_evaluations")) and _is_count(r.get("energy_only_evaluations")):
        return r["joint_evaluations"] + r["energy_only_evaluations"]
    if _is_num(r.get("evaluations")):  # historical rows
        return r["evaluations"]
    return None


def _validate_modern_row(r: dict, mrow: dict, summary: dict) -> None:
    st = r["status"]
    mp = mrow.get("prep_status")
    if r.get("prep_status") != mp:
        raise ReceiptError(f"record prep_status {r.get('prep_status')!r} differs from manifest {mp!r}")
    if "torsion_stratum" in r and r["torsion_stratum"] != mrow.get("torsion_stratum", "unknown"):
        raise ReceiptError(f"record torsion_stratum {r['torsion_stratum']!r} differs from manifest")
    if "exact_pdb_overlap" in r and r["exact_pdb_overlap"] is not mrow.get("exact_pdb_overlap"):
        raise ReceiptError(f"record exact_pdb_overlap {r['exact_pdb_overlap']!r} differs from manifest")
    if r.get("resident_mc") is not summary.get("resident_mc"):
        raise ReceiptError("record resident_mc disagrees with summary")
    if r.get("prepared_sha256") != _declared_hashes(mrow):
        raise ReceiptError("record prepared_sha256 differs from the manifest-declared digests")
    inputs = r.get("input_sha256")
    if not isinstance(inputs, dict) or not all(_is_hex64(v) for v in inputs.values()):
        raise ReceiptError("modern record lacks valid input_sha256 digests")
    if st in PREP_ONLY_STATUSES:
        if inputs:
            raise ReceiptError("preparation-failed record carries input digests")
        return
    if st == "input_failed":
        if not isinstance(r.get("failure_reason"), str) or not r["failure_reason"]:
            raise ReceiptError("input_failed record lacks failure_reason")
        return
    declared = _declared_hashes(mrow)
    for name in PREPARED_FILES:
        if name not in inputs or inputs[name] != declared.get(name):
            raise ReceiptError(f"record input_sha256 {name} does not match the prepared digest")
    if st == "completed":
        for key in ("poses_sha256", "run_manifest_sha256"):
            if not _is_hex64(r.get(key)):
                raise ReceiptError(f"completed record lacks {key}")
        if r.get("engine_schema") not in ENGINE_SCHEMAS:
            raise ReceiptError(f"completed record has unknown engine_schema {r.get('engine_schema')!r}")
        if not isinstance(r.get("top1_pb_valid"), bool):
            raise ReceiptError("completed record lacks boolean PoseBusters endpoints")
        if _symmetry_measured(r):
            if not isinstance(r.get("top9_joint"), bool) or not _nonneg_finite(r.get("top1_sym_rmsd")):
                raise ReceiptError("completed record lacks measured symmetry endpoints")
        elif r.get("top9_joint") is not None or r.get("top1_sym_rmsd") is not None:
            raise ReceiptError("record with unmeasured symmetry carries symmetry endpoints")


def _validate_records(records: list[dict], roster_rows: list[dict], modern: bool, summary: dict) -> None:
    by_id = {t["target_id"]: t for t in roster_rows}
    for r in records:
        st = r.get("status")
        if st not in TERMINAL_STATUSES:
            raise ReceiptError(f"record has unknown/non-terminal status {st!r}")
        mrow = by_id[r["target_id"]]
        mp = mrow.get("prep_status")
        if st in PREP_ONLY_STATUSES:
            if mp is not None and mp != st:
                raise ReceiptError(f"record status {st!r} disagrees with manifest prep_status {mp!r}")
        elif mp is not None and mp != "prepared":
            raise ReceiptError(f"record status {st!r} but manifest prep_status is {mp!r}")
        for key in ("backend", "scoring", "optimizer"):
            if r.get(key) is None:
                if modern:
                    raise ReceiptError(f"modern record lacks {key}")
            elif r[key] != summary.get(key):
                raise ReceiptError(f"record {key} {r[key]!r} disagrees with summary")
        for key in ("top1_sym_rmsd", "top9_sym_rmsd", "top1_direct_rmsd"):
            if r.get(key) is not None and not _nonneg_finite(r[key]):
                raise ReceiptError(f"record {key} must be a finite non-negative number, got {r[key]!r}")
        for key in ("top1_pb_valid", "top9_joint"):
            if r.get(key) is not None and not isinstance(r[key], bool):
                raise ReceiptError(f"record {key} must be boolean, got {r[key]!r}")
        for key in ("wall_seconds", "search_seconds", "evaluations"):
            if r.get(key) is not None and not _nonneg_finite(r[key]):
                raise ReceiptError(f"record {key} must be a finite non-negative number, got {r[key]!r}")
        for key in ("total_evaluations", "joint_evaluations", "energy_only_evaluations"):
            if r.get(key) is not None and not _is_count(r[key]):
                raise ReceiptError(f"record {key} must be a non-negative integer, got {r[key]!r}")
        if modern:
            _validate_modern_row(r, mrow, summary)


def _verify_roster(roster_path: Path | None, man_ids: list[str], summary: dict, expected_targets: int,
                   pinned_sha256: str | None) -> tuple[str, bool]:
    """Bind the exact frozen roster bytes to the summary receipt and the prepared manifest ids."""
    if roster_path is None:
        raise ReceiptError("modern receipt requires the frozen author roster (expected_roster) bytes")
    roster_path = Path(roster_path)
    if not roster_path.is_file():
        raise ReceiptError(f"expected roster missing: {roster_path}")
    receipt = summary.get("expected_roster")
    if (not isinstance(receipt, dict) or not _is_hex64(receipt.get("sha256"))
            or not _is_count(receipt.get("count")) or not _basename_only(receipt.get("name"))):
        raise ReceiptError("modern summary lacks a valid expected_roster receipt (name/sha256/count)")
    raw = roster_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != receipt["sha256"]:
        raise ReceiptError("expected roster bytes differ from the summary expected_roster sha256")
    if pinned_sha256 is not None and sha != pinned_sha256:
        raise ReceiptError("official roster sha256 differs from the pinned expectation")
    try:
        ids = parse_roster(raw, count=expected_targets)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ReceiptError(f"expected roster is not a valid frozen roster: {exc}") from exc
    if receipt["count"] != len(ids):
        raise ReceiptError("summary expected_roster count differs from the parsed roster")
    if set(man_ids) != set(ids):
        raise ReceiptError("prepared manifest target ids differ from the frozen expected roster")
    return sha, receipt["name"] == roster_path.name


def _modern_summary_gates(summary: dict, expected_targets: int) -> None:
    if summary.get("metrics_version") != METRICS_VERSION:
        raise ReceiptError(f"modern summary metrics_version must be {METRICS_VERSION!r}, "
                           f"got {summary.get('metrics_version')!r}")
    if summary.get("run_scope") != "full_cohort":
        raise ReceiptError(f"run_scope must be 'full_cohort', got {summary.get('run_scope')!r} (smoke/partial run)")
    if summary.get("backend") not in BACKENDS or summary.get("scoring") not in SCORINGS:
        raise ReceiptError("modern summary has invalid backend/scoring")
    if not isinstance(summary.get("resident_mc"), bool):
        raise ReceiptError("modern summary lacks boolean resident_mc")
    if not summary.get("posebusters_version"):
        raise ReceiptError("modern summary lacks posebusters_version")
    if not _is_hex64(summary.get("manifest_sha256")):
        raise ReceiptError("modern summary lacks manifest_sha256")
    if not _is_hex64(summary.get("ferrumdock_bin_sha256")):
        raise ReceiptError("modern summary lacks ferrumdock_bin_sha256")
    for key in ("manifest_path", "ferrumdock_bin"):
        if not _basename_only(summary.get(key)):
            raise ReceiptError(f"modern summary {key} must be a basename only, got {summary.get(key)!r}")
    if not _count_eq(summary.get("selected_target_count"), expected_targets) \
            or not _count_eq(summary.get("full_cohort_target_count"), expected_targets):
        raise ReceiptError("summary target counts differ from the expected cohort size")
    cov = summary.get("plan_coverage")
    if not isinstance(cov, dict) or cov.get("exact_roster_checked") is not True \
            or not _count_eq(cov.get("selected_targets"), expected_targets):
        raise ReceiptError("summary plan_coverage does not attest the exact frozen roster")


def _validate_aggregates(aggregates: dict, records: list[dict], roster_rows: list[dict], modern: bool) -> None:
    overall = aggregates['overall']
    if not _count_eq(overall.get('n_planned'), len(records)) or not _count_map_eq(
            overall.get('status_counts'), dict(Counter(r['status'] for r in records))):
        raise ReceiptError('summary aggregates disagree with the record file')
    if not modern:
        return  # Earlier metrics used different endpoint denominators.

    # Reuse the producer, including its deterministic target bootstrap, rather
    # than maintaining a second implementation of hits and subgroup membership.
    roster = {t['target_id']: t for t in roster_rows}
    rows = []
    for record in records:
        target = roster[record['target_id']]
        row = dict(record)
        for key in ('torsion_stratum', 'exact_pdb_overlap'):
            if key in target:
                row.setdefault(key, target[key])
        rows.append(row)
    try:
        expected = RUN.aggregate_all(rows)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ReceiptError(f'invalid records for summary aggregates: {exc}') from exc

    # Some receipts contain only a subset of counters. Supplied distributions
    # and stratum memberships, however, must have exactly the recomputed keys.
    def check(actual, wanted, path):
        if isinstance(wanted, dict):
            if not isinstance(actual, dict):
                raise ReceiptError(f'summary aggregates {path} must be a JSON object')
            if path.rsplit('.', 1)[-1] in ('status_counts', 'symmetry_methods', 'top1_pb_failed_checks',
                                            'by_torsion_stratum') and actual.keys() != wanted.keys():
                raise ReceiptError(f'summary aggregates {path} keys disagree with records')
            for key, value in actual.items():
                if key not in wanted:
                    raise ReceiptError(f'unknown summary aggregates field {path}.{key}')
                check(value, wanted[key], f'{path}.{key}')
        elif isinstance(wanted, list):
            if not isinstance(actual, list) or len(actual) != len(wanted):
                raise ReceiptError(f'summary aggregates {path} has invalid length')
            for i, value in enumerate(actual):
                check(value, wanted[i], f'{path}[{i}]')
        elif actual != wanted or (type(wanted) is int and type(actual) is not int) or isinstance(actual, bool):
            raise ReceiptError(f'summary aggregates {path} disagrees with records')

    check(aggregates, expected, 'aggregates')


def load_receipt(
    summary_path: Path,
    records_path: Path | None = None,
    prepared_manifest: Path | None = None,
    *,
    expected_roster: Path | None = None,
    expected_roster_sha256: str | None = None,
    expected_targets: int = EXPECTED_TARGETS,
    expected_seeds: tuple[int, ...] = EXPECTED_SEEDS,
    allow_historical: bool = False,
) -> dict:
    """Load and verify one receipt; raises ReceiptError on any failed gate.

    ``prepared_manifest`` and ``expected_roster`` are explicit inputs: the #209 summary
    stores only basenames. Their exact SHA-256 must equal ``manifest_sha256`` and
    ``expected_roster.sha256``. Records default to ``runs.jsonl.xz`` beside the summary.
    Historical receipts (no ``records_sha256``) need ``allow_historical``, may fall back
    to the summary's ``manifest_path``, and are marked ``legacy`` and unverifiable.
    """
    summary_path = Path(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ReceiptError("summary must be a JSON object")
    if summary.get("schema") != SUMMARY_SCHEMA:
        raise ReceiptError(f"unexpected summary schema: {summary.get('schema')!r}")
    if summary.get("optimizer") != REQUIRED_OPTIMIZER:
        raise ReceiptError(f"optimizer must be {REQUIRED_OPTIMIZER!r}, got {summary.get('optimizer')!r}")
    raw_seeds = summary.get("seeds")
    if not isinstance(raw_seeds, list) or any(isinstance(s, bool) or not isinstance(s, int) for s in raw_seeds):
        raise ReceiptError(f"seeds {raw_seeds!r} != expected {tuple(expected_seeds)} (partial/different cohort)")
    seeds = tuple(raw_seeds)
    if seeds != tuple(expected_seeds):
        raise ReceiptError(f"seeds {seeds} != expected {tuple(expected_seeds)} (partial/different cohort)")
    aggregates = summary.get("aggregates")
    if not isinstance(aggregates, dict):
        raise ReceiptError("summary aggregates must be a JSON object")
    overall = aggregates.get("overall")
    if not isinstance(overall, dict):
        raise ReceiptError("summary aggregates overall must be a JSON object")
    if "top1_joint" not in overall or overall["top1_joint"] is None:
        raise ReceiptError("receipt has no PoseBusters-scored joint endpoints (skip-pb run)")
    if not isinstance(overall["top1_joint"], dict):
        raise ReceiptError("summary aggregates overall.top1_joint must be a JSON object")

    declared = summary.get("records_sha256")
    modern = declared is not None
    if not modern and not allow_historical:
        raise ReceiptError("summary declares no records_sha256 (historical schema); pass allow_historical to read")
    if modern and not _is_hex64(declared):
        raise ReceiptError("summary records_sha256 is not a 64-hex digest")
    if modern:
        _modern_summary_gates(summary, expected_targets)

    rec_path = Path(records_path) if records_path else summary_path.parent / "runs.jsonl.xz"
    if not rec_path.is_file():
        raise ReceiptError(f"records file missing: {rec_path}")
    rec_sha = _sha256_file(rec_path)
    if modern and declared != rec_sha:
        raise ReceiptError(f"records SHA mismatch: summary {declared} != file {rec_sha}")

    if prepared_manifest is not None:
        man_path = Path(prepared_manifest)
    elif modern:
        raise ReceiptError("modern receipt requires the explicit prepared manifest (summary stores a basename only)")
    else:
        man_path = Path(summary.get("manifest_path") or "")
    if not man_path.is_file():
        raise ReceiptError(f"prepared manifest missing: {man_path}")
    man_sha = _sha256_file(man_path)
    if summary.get("manifest_sha256") is not None and summary["manifest_sha256"] != man_sha:
        raise ReceiptError("prepared manifest SHA differs from the one recorded in the summary")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ReceiptError(f"unexpected prepared manifest schema: {manifest.get('schema')!r}")
    roster_rows = manifest.get("targets") or []
    for t in roster_rows:
        if t.get("torsion_stratum", "unknown") not in STRATA:
            raise ReceiptError("invalid torsion stratum in prepared manifest")
        if "exact_pdb_overlap" in t and type(t["exact_pdb_overlap"]) is not bool:
            raise ReceiptError("invalid overlap flag in prepared manifest")
    roster = [t["target_id"] for t in roster_rows]
    if len(roster) != len(set(roster)):
        raise ReceiptError("duplicate target_id in prepared manifest")
    if len(roster) != expected_targets:
        raise ReceiptError(f"manifest roster has {len(roster)} targets, expected {expected_targets}")
    if summary.get("prep_arm") != manifest.get("prep_arm"):
        raise ReceiptError("summary prep_arm disagrees with the prepared manifest")

    roster_sha = roster_name_matches = None
    if modern:
        roster_sha, roster_name_matches = _verify_roster(
            expected_roster, roster, summary, expected_targets, expected_roster_sha256)

    with lzma.open(rec_path, "rt", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    ids = [(r.get("target_id"), r.get("seed")) for r in records]
    if len(ids) != len(set(ids)):
        raise ReceiptError("duplicate (target_id, seed) rows in records")
    want = {(t, s) for t in roster for s in seeds}
    got = set(ids)
    if got != want:
        raise ReceiptError(
            f"record identities != roster x seeds: missing={len(want - got)} extra={len(got - want)}"
        )
    _validate_records(records, roster_rows, modern, summary)
    _validate_aggregates(aggregates, records, roster_rows, modern)
    if modern and (
        not _count_eq(summary["plan_coverage"].get("records"), len(records))
        or ("planned_rows" in summary["plan_coverage"]
            and not _count_eq(summary["plan_coverage"]["planned_rows"], len(records)))
    ):
        raise ReceiptError("summary plan_coverage records differ from the record file")

    content_sha = hashlib.sha256(
        "\n".join(json.dumps(r, sort_keys=True) for r in sorted(
            records, key=lambda r: (r["target_id"], r["seed"]))).encode()
    ).hexdigest()
    return {
        "summary": summary,
        "records": records,
        "roster": roster_rows,
        "summary_path": str(summary_path.resolve()),
        "records_sha256": rec_sha,
        "records_content_sha256": content_sha,
        "records_sha256_verified": modern,
        "legacy": not modern,
        "verification": "modern_verified" if modern else "historical_unverifiable",
        "manifest_sha256": man_sha,
        "manifest_name_matches": summary.get("manifest_path") == man_path.name,
        "roster_sha256": roster_sha,
        "roster_name_matches": roster_name_matches,
    }


def _check_pair(a: dict, b: dict) -> None:
    """Refuse non-comparable pairs. Equal endpoint metrics alone are legitimate; exact replays are not."""
    if a["summary_path"] == b["summary_path"] or a["records_sha256"] == b["records_sha256"] \
            or a["records_content_sha256"] == b["records_content_sha256"]:
        raise ReceiptError("self/byte-identical receipt pair: nothing to compare")
    if a["legacy"] != b["legacy"]:
        raise ReceiptError("mixed legacy and modern receipts cannot be paired")
    sa, sb = a["summary"], b["summary"]
    for key in ("backend", "scoring", "optimizer", "seeds", "posebusters_version",
                "metrics_version", "run_scope", "num_modes"):
        if sa.get(key) != sb.get(key):
            raise ReceiptError(f"receipts differ in {key}: {sa.get(key)!r} vs {sb.get(key)!r}")
    if a["manifest_sha256"] != b["manifest_sha256"]:
        raise ReceiptError("receipts use different frozen prepared manifests")
    if a["roster_sha256"] != b["roster_sha256"]:
        raise ReceiptError("receipts use different official roster hashes")
    if [t["target_id"] for t in a["roster"]] != [t["target_id"] for t in b["roster"]]:
        raise ReceiptError("receipts have different rosters")


def bootstrap_paired_diff(diffs: list[float], n_draws: int = 10000, seed: int = BOOTSTRAP_SEED):
    """Deterministic target-clustered percentile 95% CI on the mean signed per-target difference (pct points)."""
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    draws = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_draws))
    lo, hi = draws[int(0.025 * (n_draws - 1))], draws[int(0.975 * (n_draws - 1))]
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def _per_target_rates(receipt: dict, pred, ids: list[str]) -> dict[str, float]:
    hits = Counter()
    total = Counter()
    for r in receipt["records"]:
        total[r["target_id"]] += 1
        if pred(r):
            hits[r["target_id"]] += 1
    return {t: hits[t] / total[t] for t in ids}


def _paired(a: dict, b: dict, pred, ids: list[str], n_draws: int) -> dict:
    ra, rb = _per_target_rates(a, pred, ids), _per_target_rates(b, pred, ids)
    diffs = [rb[t] - ra[t] for t in ids]
    return {
        "n_targets": len(ids),
        "mean_rate_a_pct": round(100.0 * statistics.fmean(ra[t] for t in ids), 2) if ids else None,
        "mean_rate_b_pct": round(100.0 * statistics.fmean(rb[t] for t in ids), 2) if ids else None,
        "mean_diff_b_minus_a_pct": round(100.0 * statistics.fmean(diffs), 2) if diffs else None,
        "ci95_diff_pct": bootstrap_paired_diff(diffs, n_draws=n_draws),
        "targets_b_better": sum(1 for d in diffs if d > 0),
        "targets_a_better": sum(1 for d in diffs if d < 0),
        "targets_tied": sum(1 for d in diffs if d == 0),
    }


def _observed(receipt: dict) -> dict:
    recs = receipt["records"]
    evals = [e for e in map(_raw_evaluations, recs) if e is not None]
    walls = [float(r["wall_seconds"]) for r in recs if _is_num(r.get("wall_seconds"))]
    searches = [float(r["search_seconds"]) for r in recs if _is_num(r.get("search_seconds"))]
    comp = [r for r in recs if r["status"] == "completed"]
    s = receipt["summary"]

    def execution(r):
        return r.get("search_execution") if r.get("search_execution") is not None else r.get("execution")

    return {
        "status_counts": dict(Counter(r["status"] for r in recs)),
        "execution_values": sorted({str(execution(r)) for r in comp if execution(r) is not None}),
        "ptx_sha256_values": sorted({r["ptx_sha256"] for r in comp if r.get("ptx_sha256")}),
        "engine_schemas": sorted({r["engine_schema"] for r in comp if r.get("engine_schema")}),
        "completed_rows_without_execution": sum(1 for r in comp if execution(r) is None),
        "symmetry_unmeasured_completed_rows": sum(1 for r in comp if not _symmetry_measured(r)),
        "effort": {
            "raw_evaluations_sum_known": sum(evals),
            "rows_with_evaluations": len(evals),
            "rows_effort_unknown": len(recs) - len(evals),
            "cap_enforced": None,
            "note": "raw engine evaluations only; no validated all-stage work cap is available",
        },
        "time": {
            "rows_with_wall": len(walls),
            "rows_wall_unknown": len(recs) - len(walls),
            "wall_total_s": round(sum(walls), 4),
            "wall_median_s": round(statistics.median(walls), 4) if walls else None,
            "wall_p90_s": round(RUN.rep.percentile(walls, 0.90), 4) if walls else None,
            "search_median_s": round(statistics.median(searches), 4) if searches else None,
            "first_result_latency_s": None,
        },
        "claimed_labels": {
            "prep_arm": s.get("prep_arm"),
            "algorithm_label": s.get("algorithm_label"),
            "run_label": s.get("run_label"),
            "resident_mc": s.get("resident_mc"),
        },
        "requested_budget": {
            k: s.get(k) for k in ("requested_exhaustiveness", "requested_mc_steps",
                                  "requested_local_evals", "num_modes", "timeout_s")
        },
        "binary": {"name": s.get("ferrumdock_bin"), "sha256": s.get("ferrumdock_bin_sha256")},
        "metrics_version": s.get("metrics_version"),
        "run_scope": s.get("run_scope"),
        "records_sha256": receipt["records_sha256"],
        "records_sha256_verified": receipt["records_sha256_verified"],
        "legacy": receipt["legacy"],
        "verification": receipt["verification"],
        "roster_sha256": receipt["roster_sha256"],
        "per_arm_summary": RUN.summarize_records(recs),
    }


def _work_match(a: dict, b: dict) -> dict:
    """Observed per-row raw-evaluation agreement; 'unknown' unless every row has it in both arms."""
    ra = {(r["target_id"], r["seed"]): _raw_evaluations(r) for r in a["records"]}
    rb = {(r["target_id"], r["seed"]): _raw_evaluations(r) for r in b["records"]}
    known = [k for k in ra if ra[k] is not None and rb[k] is not None]
    equal = sum(1 for k in known if ra[k] == rb[k])
    if len(known) < len(ra):
        status = "unknown"
    else:
        status = "observed_equal" if equal == len(known) else "observed_different"
    return {"status": status, "basis": "raw per-row engine evaluations (observed, not a validated work cap)",
            "rows_both_known": len(known), "rows_equal": equal, "rows_total": len(ra), "cap_enforced": None}


def _digest_match(a: dict, b: dict, field: str) -> dict:
    """Per-row artifact digest agreement between arms, where both rows report digests."""
    ra = {(r["target_id"], r["seed"]): r.get(field) for r in a["records"]}
    rb = {(r["target_id"], r["seed"]): r.get(field) for r in b["records"]}
    both = [k for k in ra if isinstance(ra[k], dict) and ra[k] and isinstance(rb[k], dict) and rb[k]]
    equal = sum(1 for k in both if ra[k] == rb[k])
    if not both:
        status = "unavailable"
    elif equal < len(both):
        status = "observed_different"
    elif len(both) < len(ra):
        status = "observed_equal_partial"
    else:
        status = "observed_equal"
    return {"status": status, "rows_both_available": len(both), "rows_equal": equal,
            "rows_different": len(both) - equal, "rows_total": len(ra)}


def compare_receipts(a: dict, b: dict, *, n_draws: int = 10000) -> dict:
    """Pair two verified receipts at target level (B minus A); asserts no winner."""
    _check_pair(a, b)
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    roster = a["roster"]
    ids = [t["target_id"] for t in roster]
    stratum = {t["target_id"]: t.get("torsion_stratum") or "unknown" for t in roster}
    nonoverlap = [t for t in roster if t.get("exact_pdb_overlap") is False]

    endpoints = {name: _paired(a, b, pred, ids, n_draws) for name, pred in ENDPOINTS.items()}
    primary = ENDPOINTS["top1_joint"]
    by_stratum = {
        st: _paired(a, b, primary, [t for t in ids if stratum[t] == st], n_draws)
        for st in STRATA if any(stratum[t] == st for t in ids)
    }
    ra = {(r["target_id"], r["seed"]): r for r in a["records"]}
    rb = {(r["target_id"], r["seed"]): r for r in b["records"]}
    seed_level = Counter()
    for key, r in ra.items():
        seed_level[("a" if primary(r) else "-") + ("b" if primary(rb[key]) else "-")] += 1
    obs_a, obs_b = _observed(a), _observed(b)
    return {
        "schema": "fd-posebusters-v2-paired-v1",
        "direction": "B minus A",
        "cohort": {
            "n_targets": len(ids),
            "seeds": list(a["summary"]["seeds"]),
            "n_rows_per_arm": len(a["records"]),
            "manifest_sha256": a["manifest_sha256"],
            "denominator": "planned target x seed rows; failed rows count as misses",
        },
        "protocol": {
            k: a["summary"].get(k)
            for k in ("backend", "scoring", "optimizer", "posebusters_version", "metrics_version", "run_scope")
        },
        "primary_endpoint": "top1_joint",
        "endpoints": endpoints,
        "exact_pdb_nonoverlap_top1_joint": _paired(
            a, b, primary, [t["target_id"] for t in nonoverlap], n_draws
        ),
        "by_torsion_stratum_top1_joint": by_stratum,
        "seed_level_top1_joint_discordance": {
            "both": seed_level["ab"], "a_only": seed_level["a-"],
            "b_only": seed_level["-b"], "neither": seed_level["--"],
        },
        "pairing": {
            "kind": "observational_paired_runs",
            "observational": True,
            "legacy_receipt_present": a["legacy"] or b["legacy"],
            "work_match": _work_match(a, b),
            "prepared_artifacts": _digest_match(a, b, "prepared_sha256"),
            "input_artifacts": _digest_match(a, b, "input_sha256"),
            "work_cap": {"status": "unavailable", "cap_enforced": None,
                         "note": "no validated all-stage work cap in the receipts"},
            "arm_identity": {"status": "unavailable",
                             "note": "labels are claims; no validated arm identity in the receipts"},
            "claimed_labels_differ": obs_a["claimed_labels"] != obs_b["claimed_labels"],
            "binary_sha256_differs": obs_a["binary"]["sha256"] != obs_b["binary"]["sha256"],
            "note": "matched work is not asserted: raw evaluations and digests are observed only",
        },
        "arms": {"a": obs_a, "b": obs_b},
        "interpretation": "descriptive paired differences only; no winner or promotion asserted",
    }


def compare(summary_a: Path, summary_b: Path, *, prepared_manifest: Path | None = None,
            expected_roster: Path | None = None, records_a: Path | None = None,
            records_b: Path | None = None, allow_historical: bool = False,
            expected_roster_sha256: str | None = None,
            expected_targets: int = EXPECTED_TARGETS,
            expected_seeds: tuple[int, ...] = EXPECTED_SEEDS, n_draws: int = 10000) -> dict:
    kw = dict(prepared_manifest=prepared_manifest, expected_roster=expected_roster,
              expected_targets=expected_targets, expected_seeds=expected_seeds,
              allow_historical=allow_historical, expected_roster_sha256=expected_roster_sha256)
    return compare_receipts(load_receipt(summary_a, records_a, **kw),
                            load_receipt(summary_b, records_b, **kw), n_draws=n_draws)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-a", type=Path, required=True)
    p.add_argument("--summary-b", type=Path, required=True)
    p.add_argument("--prepared-manifest", type=Path, default=None,
                   help="shared frozen prepared manifest both runs used (SHA-256 checked against each summary)")
    p.add_argument("--expected-roster", type=Path, default=None,
                   help="frozen author roster bytes (SHA-256 checked against each summary; required for modern receipts)")
    p.add_argument("--records-a", type=Path, default=None, help="default: runs.jsonl.xz beside summary A")
    p.add_argument("--records-b", type=Path, default=None, help="default: runs.jsonl.xz beside summary B")
    p.add_argument("--allow-historical", action="store_true")
    p.add_argument("--expected-roster-sha256", default=None, help="optional extra pin on the roster bytes")
    p.add_argument("--expected-targets", type=int, default=EXPECTED_TARGETS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(EXPECTED_SEEDS))
    p.add_argument("--n-draws", type=int, default=10000)
    p.add_argument("--out", type=Path, default=None, help="write JSON here (default: stdout only)")
    args = p.parse_args()
    try:
        result = compare(args.summary_a, args.summary_b, prepared_manifest=args.prepared_manifest,
                         expected_roster=args.expected_roster, records_a=args.records_a,
                         records_b=args.records_b, allow_historical=args.allow_historical,
                         expected_roster_sha256=args.expected_roster_sha256,
                         expected_targets=args.expected_targets, expected_seeds=tuple(args.seeds),
                         n_draws=args.n_draws)
    except ReceiptError as exc:
        sys.exit(f"error: {exc}")
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
