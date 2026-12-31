#!/usr/bin/env python3
"""Aggregate effort and historical hit counts for the PB2-308 sealed GPU rematch.

Reads the sealed rematch directory (`rows.json` and `sealed_gpu_receipt.json`),
verifies `prepared_manifest.json` (including SHA-256), `fd-leakage-audit-v2`,
and every per-task `manifest.json` referenced by the sealed receipt, and emits
aggregate CSV counts stratified by cohort (`full`, `strict_both`) and ligand
active torsion count (`all`, `lt8`, `ge8`).

Historical hit labels are preserved as-is without recomputing RMSD or chemistry.
`scale_effort.decompose_effort` is applied only to random-start arms (`random`);
torsion-bank arms (`torsion-bank`) use only the ordinary unbudgeted MC
solve identities, without inferring a retry cap or per-chain distribution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from scale_effort import decompose_effort

DEFAULT_REMATCH_DIR = REPO / "benchmarks/results/pb2_308_gpu_rematch_2026-12-25"
DEFAULT_PREPARED_MANIFEST = REPO / "data/local/pb2-308-v1/pb2_308_bench_2026-12-24/prepared_manifest.json"

COHORTS = ("full", "strict_both")
TORSION_BANDS = ("all", "lt8", "ge8")
VALID_INIT_SAMPLERS = ("random", "torsion-bank")
# These arms must declare their sampler; it is never defaulted to random.
TORSION_BANK_ARMS = frozenset({
    "G2_deep_s05_wide_core",
    "G3_deep_v2_promoted",
    "G4_deep_core_v1_r1_r2_s05",
    "G5_deep_core_v1_p20_r2_s05",
})
MC_STEPS = 30

INIT_FIELDS = ("init_attempts", "init_failures", "proposal_failures")
CSV_FIELDS = [
    "cohort", "torsion_band", "arm", "init_sampler", "targets", "unresolved_targets", "tasks",
    "top1_sym_hits", "top9_sym_hits", "top1_joint_hits",
    "chains_requested", "chains_completed", "missing_chains",
    "tasks_with_chain_shortfall", "max_missing_chains", "missing_proposals",
    "total_evaluations", "total_local_solves", "failed_local_solves",
    *INIT_FIELDS,
]

SHARED_RECORD_FIELDS = (
    "task_id", "status", "screen_status", "failure_kind", "error",
    "total_evaluations", "chains_requested", "chains_completed", "modes_written",
    "manifest_sha256", "poses_pdbqt_sha256", "poses_sdf_sha256", "scores_tsv_sha256", "task_dir",
)
SHARED_COUNT_FIELDS = ("total_evaluations", "chains_requested", "chains_completed", "modes_written")

EFFORT_COUNTERS = (
    "chains_requested", "chains_completed", "mc_proposals_requested", "mc_proposals_completed",
    "total_evaluations", "energy_only_evaluations", "total_local_solves",
    "converged_local_solves", "truncated_local_solves", "failed_local_solves", "num_modes_written",
)

Key = tuple[str, str, int]  # (arm, target_id, seed)


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        _require(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _finite_float(text: str) -> float:
    """Reject NaN, Infinity, and literals such as 1e999 that overflow."""
    value = float(text)
    _require(math.isfinite(value), f"non-finite JSON number: {text}")
    return value


def _load_json(path: Path, label: str) -> tuple[object, str]:
    """Return the strictly parsed document and the SHA-256 of its bytes."""
    _require(path.is_file(), f"missing {label}: {path}")
    data = path.read_bytes()
    try:
        doc = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except ValueError as exc:  # includes decode errors
        raise ValueError(f"{label}: {exc}") from exc
    return doc, hashlib.sha256(data).hexdigest()


def _counted_ids(obj: dict, ids_key: str, count_key: str) -> set[str] | None:
    """Return a unique string ID set that matches its declared count, else None."""
    ids = obj.get(ids_key)
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        return None
    unique = set(ids)
    count = obj.get(count_key)
    return unique if len(unique) == len(ids) and _is_int(count) and count == len(unique) else None


def _load_prepared_manifest(path: Path, receipt_sha: str, cli_sha: str | None) -> dict[str, dict]:
    doc, sha = _load_json(path, "prepared_manifest.json")
    _require(isinstance(doc, dict), "prepared_manifest.json must be an object")
    _require(sha == receipt_sha, f"prepared_manifest.json SHA-256 mismatch: {sha} != {receipt_sha}")
    _require(
        cli_sha is None or sha == cli_sha,
        f"prepared_manifest.json SHA-256 differs from --prepared-manifest-sha256: {sha}",
    )
    schema = doc.get("schema_version")
    _require(schema == "pb2-308-prepared-manifest-v1", f"unsupported prepared manifest schema: {schema!r}")
    rows = doc.get("targets")
    _require(isinstance(rows, list) and bool(rows), "prepared_manifest.json missing targets")
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _require(
        hashlib.sha256(blob).hexdigest() == doc.get("targets_sha256"),
        "prepared_manifest.json targets_sha256 mismatch",
    )
    _require(
        _is_int(doc.get("roster_count")) and doc["roster_count"] == len(rows),
        "prepared_manifest.json roster_count mismatch",
    )

    by_target: dict[str, dict] = {}
    for row in rows:
        _require(isinstance(row, dict), "prepared target entry must be an object")
        tid = row.get("target_id")
        _require(_is_text(tid), "invalid target_id in prepared_manifest.json")
        _require(tid not in by_target, f"duplicate target_id in prepared_manifest.json: {tid}")
        _require(type(row.get("ligand_identity_match")) is bool, f"{tid}: invalid ligand_identity_match")
        for field in ("ligand_fdmol_sha256", "ligand_fdmol"):
            _require(_is_text(row.get(field)), f"{tid}: missing {field}")
        _require(Path(row["ligand_fdmol"]).parent.name == tid, f"{tid}: ligand_fdmol path does not match target_id")
        by_target[tid] = row

    mismatches = doc.get("identity_mismatch_targets")
    _require(
        isinstance(mismatches, list) and len(mismatches) == len(set(mismatches)),
        "invalid identity_mismatch_targets in prepared_manifest.json",
    )
    _require(
        sorted(mismatches) == sorted(t for t, r in by_target.items() if not r["ligand_identity_match"]),
        "prepared_manifest.json identity_mismatch_targets drift",
    )
    return by_target


def _load_leakage_strict_ids(path: Path, target_ids: set[str], unresolved_ids: set[str]) -> set[str]:
    """Validate the leakage audit and return targets strict against both panels."""
    doc, _ = _load_json(path, "leakage audit JSON")
    _require(isinstance(doc, dict), "leakage audit JSON must be an object")
    _require(doc.get("schema") == "fd-leakage-audit-v2", f"unsupported leakage audit schema: {doc.get('schema')!r}")
    _require(
        _is_int(doc.get("pb2_count")) and doc["pb2_count"] == len(target_ids),
        "leakage audit pb2_count mismatch",
    )

    strict: list[set[str]] = []
    for name, count_key in (("dev_vs_pb2", "panel_v2_dev_count"), ("held_out_vs_pb2", "panel_v2_held_out_count")):
        sec = doc.get(name)
        _require(isinstance(sec, dict), f"missing leakage audit section: {name}")
        train_count = sec.get("train_count")
        _require(
            _is_int(train_count) and train_count > 0 and train_count == doc.get(count_key),
            f"{name}: invalid train_count",
        )
        _require(
            _is_int(sec.get("test_count")) and sec["test_count"] == len(target_ids),
            f"{name}: test_count mismatch",
        )
        pairs = sec.get("pairs")
        _require(isinstance(pairs, list), f"{name}: missing pairs list")
        seen: set[tuple[str, str]] = set()
        for pair in pairs:
            _require(isinstance(pair, dict), f"{name}: invalid pair entry")
            key = (pair.get("train_id"), pair.get("target_id"))
            _require(all(isinstance(x, str) for x in key), f"{name}: invalid pair IDs")
            _require(key not in seen, f"{name}: duplicate pair {key}")
            seen.add(key)
        _require(
            len({train for train, _ in seen}) == train_count
            and {test for _, test in seen} == target_ids
            and len(seen) == train_count * len(target_ids),
            f"{name}: pair roster mismatch",
        )
        ids = _counted_ids(sec, "clean_strict_ids", "clean_strict_count")
        _require(ids is not None, f"{name}: invalid clean_strict_ids, clean_strict_count, or duplicate ID")
        _require(ids <= target_ids, f"{name}: clean_strict_ids outside PB2 roster")
        _require(ids.isdisjoint(unresolved_ids), f"{name}: unresolved target in clean_strict_ids")
        strict.append(ids)

    intersection = strict[0] & strict[1]
    both = doc.get("pb2_strict_against_both")
    _require(isinstance(both, dict), "missing pb2_strict_against_both in leakage audit")
    _require(
        _counted_ids(both, "ids", "count") == intersection,
        "pb2_strict_against_both disagrees with dev_vs_pb2 & held_out_vs_pb2 intersection",
    )
    return intersection


def _index_by_key(items: list, expected_keys: set[Key], label: str) -> dict[Key, dict]:
    indexed: dict[Key, dict] = {}
    for item in items:
        _require(isinstance(item, dict), f"{label}: entry must be an object")
        key = (item.get("arm"), item.get("target_id"), item.get("seed"))
        _require(
            isinstance(key[0], str) and isinstance(key[1], str) and _is_int(key[2]),
            f"{label}: invalid (arm, target_id, seed) key",
        )
        _require(key not in indexed, f"{label}: duplicate key {key}")
        _require(key in expected_keys, f"{label}: unexpected key {key}")
        indexed[key] = item
    missing = expected_keys - set(indexed)
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} keys (first: {min(missing)})")
    return indexed


def _arm_samplers(receipt: dict, arms: list[str]) -> dict[str, str]:
    provenance = receipt.get("arm_provenance")
    _require(isinstance(provenance, list), "missing arm_provenance in sealed receipt")
    samplers: dict[str, str] = {}
    for entry in provenance:
        _require(isinstance(entry, dict) and isinstance(entry.get("arm"), str), "invalid arm_provenance entry")
        arm = entry["arm"]
        _require(arm not in samplers, f"duplicate arm_provenance for {arm}")
        cfg = entry.get("configuration")
        _require(isinstance(cfg, dict), f"{arm}: missing arm_provenance.configuration")
        _require(
            arm not in TORSION_BANK_ARMS or cfg.get("init_sampler") == "torsion-bank",
            f"{arm}: known torsion-bank arm must declare init_sampler 'torsion-bank'",
        )
        sampler = cfg.get("init_sampler", "random")
        _require(sampler in VALID_INIT_SAMPLERS, f"{arm}: unsupported init_sampler {sampler!r}")
        samplers[arm] = sampler
    _require(set(samplers) == set(arms), "arm_provenance arms do not match receipt arms")
    return samplers


def _check_record(row: dict, rec: dict, prep: dict, tid: str, seed: int, label: str) -> None:
    """Check one rows.json row against its receipt record and prepared target."""
    for field in SHARED_RECORD_FIELDS:
        _require(field in row and field in rec, f"{label}: missing shared field {field}")
        _require(
            type(row[field]) is type(rec[field]) and row[field] == rec[field],
            f"{label}: rows.json vs receipt drift on {field}",
        )
    for field in SHARED_COUNT_FIELDS:
        _require(_is_nonneg_int(rec[field]), f"{label}: invalid {field}")
    modes = rec["modes_written"]
    _require(modes <= 9, f"{label}: invalid modes_written")
    _require(
        rec["status"] == "ok"
        and rec["screen_status"] == "completed"
        and rec["failure_kind"] is None
        and rec["error"] is None,
        f"{label}: unsupported non-ok task status {rec['status']!r}/{rec['screen_status']!r}",
    )
    task_id = f"{tid}__s{seed}"
    _require(rec["task_id"] == task_id, f"{label}: unexpected task_id {rec['task_id']!r}")
    _require(
        isinstance(rec["task_dir"], str) and Path(rec["task_dir"]).name == task_id,
        f"{label}: task_dir does not match task_id",
    )
    _require(_is_text(rec["manifest_sha256"]), f"{label}: missing manifest_sha256")
    _require(
        type(row.get("ligand_identity_match")) is bool
        and row["ligand_identity_match"] == prep["ligand_identity_match"],
        f"{label}: ligand_identity_match drift vs prepared_manifest",
    )

    hit = row.get("sym_first_hit")
    _require(
        _is_nonneg_int(hit) and hit <= 9 and (hit == 0 or hit <= modes),
        f"{label}: invalid sym_first_hit {hit!r}",
    )
    for field in ("top1_pb_valid", "top1_joint_hit"):
        _require(type(row.get(field)) is bool, f"{label}: invalid {field}")
    _require(
        row["top1_joint_hit"] == (hit == 1 and row["top1_pb_valid"]),
        f"{label}: top1_joint_hit inconsistent with same-pose sym_first_hit and top1_pb_valid",
    )
    if not prep["ligand_identity_match"]:
        _require(hit == 0 and not row["top1_joint_hit"], f"{label}: unresolved target must be retained as miss")


def _check_manifest(
    manifest: object, sha: str, rec: dict, prep: dict, tid: str, seed: int, sampler: str, label: str
) -> int:
    """Check one task manifest's seal, configuration, and inputs; return its torsion count."""
    _require(isinstance(manifest, dict), f"{label}: manifest.json must be an object")
    _require(
        sha == rec["manifest_sha256"],
        f"{label}: manifest.json SHA-256 mismatch ({sha} != {rec['manifest_sha256']})",
    )
    _require(
        manifest.get("status") == "completed" and _is_int(manifest.get("exit_code")) and manifest["exit_code"] == 0,
        f"{label}: task manifest status/exit_code not completed/0",
    )
    cfg = manifest.get("configuration")
    _require(isinstance(cfg, dict), f"{label}: missing configuration")
    steps = cfg.get("mc_steps_per_chain")
    _require(_is_int(steps) and steps == MC_STEPS, f"{label}: invalid mc_steps_per_chain")
    _require(
        all(_is_int(cfg.get(field)) for field in ("seed", "exhaustiveness", "local_max_evaluations"))
        and cfg["seed"] == seed
        and cfg.get("backend") == "cuda"
        and cfg.get("search_execution") == "resident-mc"
        and cfg.get("search_strategy") == "mc-chains@1"
        and cfg.get("search_evaluation_budget") is None
        and cfg.get("local_max_evaluations") == 128
        and cfg.get("init_sampler", "random") == sampler,
        f"{label}: task configuration mismatch",
    )

    inputs = manifest.get("inputs")
    _require(isinstance(inputs, dict), f"{label}: missing inputs")
    ligand = inputs.get("ligand")
    _require(isinstance(ligand, dict), f"{label}: missing inputs.ligand")
    _require(
        ligand.get("fdmol_sha256") == prep["ligand_fdmol_sha256"],
        f"{label}: ligand fdmol_sha256 mismatch vs prepared_manifest",
    )
    if "ligand_sha256" in prep:
        _require(
            ligand.get("pdbqt_sha256") == prep["ligand_sha256"],
            f"{label}: ligand pdbqt_sha256 mismatch vs prepared_manifest",
        )
    path = ligand.get("fdmol_path")
    _require(
        isinstance(path, str)
        and Path(path).parent.name == tid
        and Path(path).name == Path(prep["ligand_fdmol"]).name,
        f"{label}: ligand fdmol_path identity mismatch",
    )
    if "receptor_fdmol_sha256" in prep:
        receptor = inputs.get("receptor")
        _require(isinstance(receptor, dict), f"{label}: missing inputs.receptor")
        _require(
            receptor.get("fdmol_sha256") == prep["receptor_fdmol_sha256"]
            and isinstance(receptor.get("fdmol_path"), str)
            and Path(receptor["fdmol_path"]).parent.name == tid,
            f"{label}: receptor identity or fdmol_sha256 mismatch",
        )
    torsions = ligand.get("active_torsion_count")
    _require(_is_nonneg_int(torsions), f"{label}: invalid active_torsion_count")
    return torsions


def _task_counts(manifest: dict, rec: dict, hit: int, joint: bool, sampler: str, label: str) -> dict[str, int]:
    """Validate one task's effort and return its additive CSV counts."""
    effort = manifest.get("effort")
    _require(isinstance(effort, dict), f"{label}: missing effort object")
    for key in EFFORT_COUNTERS:
        _require(_is_nonneg_int(effort.get(key)), f"{label}: invalid effort.{key}")
    requested = effort["chains_requested"]
    completed = effort["chains_completed"]
    solves = effort["total_local_solves"]
    _require(
        0 < completed <= requested
        and effort["mc_proposals_requested"] == MC_STEPS * requested
        and effort["mc_proposals_completed"] == MC_STEPS * completed
        and effort["energy_only_evaluations"] == 0,
        f"{label}: inconsistent chain or proposal counts",
    )
    _require(
        solves
        == effort["failed_local_solves"] + effort["converged_local_solves"] + effort["truncated_local_solves"]
        and 0 < effort["total_evaluations"] <= 128 * solves,
        f"{label}: inconsistent local solve counts or evaluation cap",
    )
    _require(
        manifest["configuration"].get("exhaustiveness") == requested == rec["chains_requested"]
        and completed == rec["chains_completed"]
        and effort["total_evaluations"] == rec["total_evaluations"]
        and effort["num_modes_written"] == rec["modes_written"],
        f"{label}: effort counts drift vs receipt",
    )

    missing = requested - completed
    counts = {
        "tasks": 1,
        "top1_sym_hits": int(hit == 1),
        "top9_sym_hits": int(1 <= hit <= 9),
        "top1_joint_hits": int(joint),
        "chains_requested": requested,
        "chains_completed": completed,
        "missing_chains": missing,
        "tasks_with_chain_shortfall": int(missing > 0),
        "missing_proposals": missing * MC_STEPS,
        "total_evaluations": effort["total_evaluations"],
        "total_local_solves": solves,
        "failed_local_solves": effort["failed_local_solves"],
    }
    if sampler == "random":
        try:
            phases = decompose_effort(effort, MC_STEPS)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        counts.update((key, phases[key]) for key in INIT_FIELDS)
    else:
        # Each attempted proposal pays for one solve, and each completed
        # chain has one successful initialization. Neither identity needs
        # the retry cap (which differs across these historical binaries).
        proposals = effort["mc_proposals_completed"]
        attempts = solves - proposals
        _require(
            attempts >= requested,
            f"{label}: torsion-bank total_local_solves below minimum chain starts",
        )
        init_failures = attempts - completed
        proposal_failures = effort["failed_local_solves"] - init_failures
        _require(
            0 <= proposal_failures <= proposals,
            f"{label}: inconsistent torsion-bank proposal failures",
        )
        counts.update(init_attempts=attempts, init_failures=init_failures, proposal_failures=proposal_failures)
    return counts


def build_report(
    rematch_dir: Path,
    prepared_manifest: Path,
    leakage_audit: Path,
    *,
    data_root: Path = REPO,
    prepared_manifest_sha256: str | None = None,
) -> list[dict[str, object]]:
    """Validate all sealed rematch inputs and return aggregate CSV row dicts."""
    receipt, _ = _load_json(rematch_dir / "sealed_gpu_receipt.json", "sealed_gpu_receipt.json")
    rows, _ = _load_json(rematch_dir / "rows.json", "rows.json")
    _require(isinstance(receipt, dict), "sealed_gpu_receipt.json must be an object")
    _require(isinstance(rows, list), "rows.json must be a list")
    schema = receipt.get("schema_version")
    _require(schema == "pb2-308-gpu-sealed-receipt-v1", f"unsupported sealed receipt schema: {schema!r}")
    failures = receipt.get("dock_failures")
    _require(
        _is_int(failures) and failures == 0,
        f"unsupported non-zero dock_failures in sealed receipt: {failures!r}",
    )
    manifest_sha = receipt.get("prepared_manifest_sha256")
    _require(_is_text(manifest_sha), "sealed receipt missing prepared_manifest_sha256")
    targets = _load_prepared_manifest(prepared_manifest, manifest_sha, prepared_manifest_sha256)
    target_ids = set(targets)
    unresolved_ids = {tid for tid, t in targets.items() if not t["ligand_identity_match"]}
    strict_ids = _load_leakage_strict_ids(leakage_audit, target_ids, unresolved_ids)

    arms = receipt.get("arms")
    seeds = receipt.get("seeds")
    _require(isinstance(arms, list) and bool(arms) and all(isinstance(a, str) for a in arms), "invalid receipt arms")
    _require(len(arms) == len(set(arms)), "duplicate arm in sealed receipt")
    _require(isinstance(seeds, list) and bool(seeds) and all(_is_int(s) for s in seeds), "invalid receipt seeds")
    _require(len(seeds) == len(set(seeds)), "duplicate seed in sealed receipt")
    samplers = _arm_samplers(receipt, arms)

    expected_keys = {(arm, tid, seed) for arm in arms for tid in target_ids for seed in seeds}
    for field, expected in (("total_targets", len(target_ids)), ("total_tasks", len(expected_keys))):
        _require(_is_int(receipt.get(field)) and receipt[field] == expected, f"sealed receipt {field} mismatch")
    records = receipt.get("records")
    _require(isinstance(records, list), "sealed receipt missing records")
    rec_by_key = _index_by_key(records, expected_keys, "sealed_gpu_receipt.records")
    row_by_key = _index_by_key(rows, expected_keys, "rows.json")

    torsions_by_target: dict[str, int] = {}
    tasks: list[tuple[str, str, dict[str, int]]] = []  # (arm, target_id, counts)
    for key in sorted(expected_keys):
        arm, tid, seed = key
        label = f"{arm}/{tid}/s{seed}"
        rec, row, prep = rec_by_key[key], row_by_key[key], targets[tid]
        _check_record(row, rec, prep, tid, seed, label)

        task_dir = data_root / rec["task_dir"]  # an absolute task_dir replaces data_root
        manifest, sha = _load_json(task_dir / "manifest.json", f"{label} manifest.json")
        torsions = _check_manifest(manifest, sha, rec, prep, tid, seed, samplers[arm], label)
        previous = torsions_by_target.setdefault(tid, torsions)
        _require(previous == torsions, f"{label}: active_torsion_count drift ({torsions} != {previous})")

        counts = _task_counts(manifest, rec, row["sym_first_hit"], row["top1_joint_hit"], samplers[arm], label)
        tasks.append((arm, tid, counts))

    in_band = {"all": lambda n: True, "lt8": lambda n: n < 8, "ge8": lambda n: n >= 8}
    out_rows: list[dict[str, object]] = []
    for cohort in COHORTS:
        cohort_ids = target_ids if cohort == "full" else strict_ids
        for band in TORSION_BANDS:
            band_ids = {tid for tid in cohort_ids if in_band[band](torsions_by_target[tid])}
            for arm in sorted(arms):
                total: Counter = Counter()
                max_missing = 0
                for task_arm, tid, counts in tasks:
                    if task_arm == arm and tid in band_ids:
                        total.update(counts)
                        max_missing = max(max_missing, counts["missing_chains"])
                out = {field: total[field] for field in CSV_FIELDS}
                out.update(
                    cohort=cohort,
                    torsion_band=band,
                    arm=arm,
                    init_sampler=samplers[arm],
                    targets=len(band_ids),
                    unresolved_targets=len(band_ids & unresolved_ids),
                    max_missing_chains=max_missing,
                )
                out_rows.append(out)
    return out_rows


def format_csv(rows: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rematch-dir", type=Path, default=DEFAULT_REMATCH_DIR)
    parser.add_argument("--prepared-manifest", type=Path, default=DEFAULT_PREPARED_MANIFEST)
    parser.add_argument("--prepared-manifest-sha256", type=str, default=None)
    parser.add_argument("--leakage-audit", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, default=None, help="Output CSV path (default: stdout)")
    args = parser.parse_args(argv)

    text = format_csv(build_report(
        args.rematch_dir,
        args.prepared_manifest,
        args.leakage_audit,
        data_root=args.data_root,
        prepared_manifest_sha256=args.prepared_manifest_sha256,
    ))
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
