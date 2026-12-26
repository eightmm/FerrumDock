#!/usr/bin/env python3
"""Timing-only same-receptor screening benchmark: FerrumDock screen resident CUDA vs Uni-Dock --gpu_batch.

Reuses batch planning, command construction, timing extraction, and GPU locking
helpers from ``run_external_panel.py``. Designed for many distinct prepared
ligands docked against a single receptor at a fixed box without crystal pose
references (timing-only, no fake RMSD, all failures retained in denominators).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
import compare_engines as ce
import run_external_panel as ext

# Scheduling controls only. The underlying search flags must match the parent arm.
STREAM_ARMS = {
    f"fd_screen_rmc_{schedule}_stream16": f"fd_screen_rmc_{schedule}"
    for schedule in ("1024x15", "high")
}
RAGGED_ARM = 'fd_screen_rmc_1024x15_ragged16'
ORDERED_ARM = 'fd_screen_rmc_1024x15_ordered16'
SLOT_ARMS = {
    'fd_screen_rmc_1024x15_stream32': (32, False),
    'fd_screen_rmc_1024x15_dynamic16': (16, True),
    'fd_screen_rmc_1024x15_dynamic32': (32, True),
}
FD_SCREEN_ARMS = (
    *SLOT_ARMS,
    ORDERED_ARM,
    RAGGED_ARM,
    *STREAM_ARMS,
    "fd_screen_resident_wide",
    "fd_screen_rmc_auto",
    *(f"fd_screen_{name.removeprefix('fd_cuda_')}" for name in ext.RESIDENT_SCHEDULES),
)
ALL_ARMS = FD_SCREEN_ARMS + ext.UNIDOCK_BATCH_ARMS
DEFAULT_ARMS = ("fd_screen_resident_wide", "unidock_gpu_balance_batch")
FD_SCREEN_MANIFEST_SCHEMA = "fd-screen-manifest-v1"
MAX_TASK_ID_LEN = 64


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_box(box: dict, label: str) -> dict:
    if not isinstance(box, dict):
        raise ValueError(f"{label}: box must be a JSON object")
    for field in ("center", "size"):
        vals = box.get(field)
        if not isinstance(vals, list) or len(vals) != 3 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in vals
        ):
            raise ValueError(f"{label}: invalid box.{field}")
        if field == "size" and min(float(v) for v in vals) <= 0:
            raise ValueError(f"{label}: nonpositive box.size")
    return {"center": [float(v) for v in box["center"]], "size": [float(v) for v in box["size"]]}


def _resolve_path(base: Path, raw: str | Path, label: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = (base / p).resolve()
    else:
        p = p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{label}: missing file {p}")
    return p


def load_screen_cases(manifest_path: Path) -> tuple[list[str], dict[str, tuple[dict[str, Path], dict]]]:
    """Load and validate a same-receptor, fixed-box prepared screening manifest.

    Returns ``(target_ids, cases)`` compatible with ``ext.plan_unidock_batches``
    while also enforcing distinct ``.fdmol`` ligand files and identical
    ``.fdmol`` receptor files across the group.
    """
    manifest_path = manifest_path.resolve()
    base = manifest_path.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("screen benchmark manifest must be a JSON object")

    if "ligands" in raw:
        rec_pdbqt = _resolve_path(base, raw["receptor_pdbqt"], "receptor_pdbqt")
        rec_fdmol = _resolve_path(base, raw["receptor_fdmol"], "receptor_fdmol")
        if "box" in raw and raw["box"] is not None:
            box = _validate_box(raw["box"], "manifest")
            box_path = None
        elif "box_json" in raw and raw["box_json"]:
            box_path = _resolve_path(base, raw["box_json"], "box_json")
            box = _validate_box(json.loads(box_path.read_text(encoding="utf-8")), str(box_path))
        else:
            raise ValueError("manifest requires 'box' or 'box_json'")
        entries = raw["ligands"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest 'ligands' must be a non-empty list")
        items = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"ligands[{idx}] must be an object")
            tid = entry.get("task_id")
            if not isinstance(tid, str) or not tid:
                raise ValueError(f"ligands[{idx}] missing task_id")
            items.append((
                tid,
                {
                    "receptor": rec_pdbqt,
                    "receptor_manifest": rec_fdmol,
                    "ligand": _resolve_path(base, entry["ligand_pdbqt"], f"{tid}.ligand_pdbqt"),
                    "ligand_manifest": _resolve_path(base, entry["ligand_fdmol"], f"{tid}.ligand_fdmol"),
                    **({"box": box_path} if box_path is not None else {}),
                },
                box,
            ))
    elif "targets" in raw:
        targets = raw["targets"]
        if not isinstance(targets, dict) or not targets:
            raise ValueError("manifest 'targets' must be a non-empty object")
        items = []
        for tid, meta in targets.items():
            if not isinstance(meta, dict):
                raise ValueError(f"target {tid!r} must be an object")
            if "dir" in meta:
                tdir = (base / meta["dir"]).resolve() if not Path(meta["dir"]).is_absolute() else Path(meta["dir"]).resolve()
                paths = {
                    "receptor": _resolve_path(tdir, "receptor.pdbqt", f"{tid}.receptor"),
                    "receptor_manifest": _resolve_path(tdir, "receptor.fdmol", f"{tid}.receptor_manifest"),
                    "ligand": _resolve_path(tdir, "ligand.pdbqt", f"{tid}.ligand"),
                    "ligand_manifest": _resolve_path(tdir, "ligand.fdmol", f"{tid}.ligand_manifest"),
                    "box": _resolve_path(tdir, "box.json", f"{tid}.box"),
                }
                box = _validate_box(json.loads(paths["box"].read_text(encoding="utf-8")), tid)
            else:
                paths = {
                    "receptor": _resolve_path(base, meta["receptor_pdbqt"], f"{tid}.receptor_pdbqt"),
                    "receptor_manifest": _resolve_path(base, meta["receptor_fdmol"], f"{tid}.receptor_fdmol"),
                    "ligand": _resolve_path(base, meta["ligand_pdbqt"], f"{tid}.ligand_pdbqt"),
                    "ligand_manifest": _resolve_path(base, meta["ligand_fdmol"], f"{tid}.ligand_fdmol"),
                }
                if "box" in meta and meta["box"] is not None:
                    box = _validate_box(meta["box"], tid)
                else:
                    bpath = _resolve_path(base, meta["box_json"], f"{tid}.box_json")
                    paths["box"] = bpath
                    box = _validate_box(json.loads(bpath.read_text(encoding="utf-8")), tid)
            items.append((tid, paths, box))
    else:
        raise ValueError("manifest must contain 'ligands' or 'targets'")

    target_ids: list[str] = []
    cases: dict[str, tuple[dict[str, Path], dict]] = {}
    for tid, paths, box in items:
        if len(tid) > MAX_TASK_ID_LEN or not ext._SAFE_ID.fullmatch(tid):
            raise ValueError(f"target id {tid!r} must be 1..{MAX_TASK_ID_LEN} chars matching {ext._SAFE_ID.pattern}")
        if tid in cases:
            raise ValueError(f"duplicate task_id {tid!r}")
        target_ids.append(tid)
        cases[tid] = (paths, box)

    plan_screen_batches(target_ids, cases, max_batch=len(target_ids), require_single_group=True)
    return target_ids, cases


def plan_screen_batches(
    target_ids: list[str],
    cases: dict[str, tuple[dict[str, Path], dict]],
    max_batch: int = ext.DEFAULT_BATCH_MAX,
    *,
    require_single_group: bool = True,
) -> list[list[str]]:
    """Plan bounded batches via ``ext.plan_unidock_batches`` plus ``.fdmol`` identity checks."""
    batches = ext.plan_unidock_batches(target_ids, cases, max_batch=max_batch)

    receptor_fdmol_hashes: set[str] = set()
    group_keys: set[tuple] = set()
    ligand_fdmol_owner: dict[str, str] = {}
    for tid in target_ids:
        paths, box = cases[tid]
        rec_fd_hash = _sha256(paths["receptor_manifest"])
        receptor_fdmol_hashes.add(rec_fd_hash)
        group_keys.add((
            _sha256(paths["receptor"]),
            rec_fd_hash,
            tuple(float(v) for v in box["center"]),
            tuple(float(v) for v in box["size"]),
        ))
        lig_fd_hash = _sha256(paths["ligand_manifest"])
        if lig_fd_hash in ligand_fdmol_owner:
            raise ValueError(
                f"targets {ligand_fdmol_owner[lig_fd_hash]!r} and {tid!r} have identical ligand.fdmol files"
            )
        ligand_fdmol_owner[lig_fd_hash] = tid

    if require_single_group and (len(group_keys) != 1 or len(receptor_fdmol_hashes) != 1):
        raise ValueError("same-receptor fixed-box benchmark requires all ligands to share one receptor and box")
    return batches


def build_ferrumdock_screen_command(
    arm: str,
    ferrumdock_bin: str,
    screen_manifest: Path,
    out_dir: Path,
    seed: int,
    device_ordinal: int = 0,
) -> list[str]:
    """Build exact ``ferrumdock screen`` resident CUDA argv for ``arm``."""
    if arm not in FD_SCREEN_ARMS:
        raise ValueError(f"unsupported FerrumDock screen arm: {arm}")
    argv = [
        ferrumdock_bin, "screen",
        "--manifest", str(screen_manifest),
        "--out-dir", str(out_dir),
        "--backend", "cuda",
        "--scoring", "vina",
        "--num-modes", "9",
        "--seed", str(seed),
        "--device-ordinal", str(device_ordinal),
        "--overwrite",
        "--profile-stages",
    ]
    if arm in (RAGGED_ARM, ORDERED_ARM):
        argv.append('--ragged-mc' if arm == RAGGED_ARM else '--ordered-pair-gradients')
        arm = 'fd_screen_rmc_1024x15_stream16'
    width, dynamic = SLOT_ARMS.get(arm, (16, False))
    if arm in SLOT_ARMS:
        arm = 'fd_screen_rmc_1024x15_stream16'
    if dynamic:
        argv.append('--dynamic-slots')
    if arm in STREAM_ARMS:
        argv.extend(["--max-inflight", str(width), "--output-worker"])
        arm = STREAM_ARMS[arm]
    if arm == "fd_screen_resident_wide":
        argv.extend(["--policy-preset", "resident-wide@1"])
    elif arm == "fd_screen_rmc_auto":
        argv.extend(["--resident-mc", "--optimizer", "opt00", "--search-strategy", "mc"])
    else:
        sched_key = "fd_cuda_" + arm.removeprefix("fd_screen_")
        chains, steps = ext.RESIDENT_SCHEDULES[sched_key]
        argv.extend([
            "--resident-mc",
            "--optimizer", "opt00",
            "--search-strategy", "mc",
            "--exhaustiveness", str(chains),
            "--mc-steps", str(steps),
            "--local-evals", "128",
        ])
    return argv


def _empty_timing_record(
    arm: str,
    tid: str,
    seed: int,
    batch_id: str,
    batch: list[str],
    timeout_s: int,
) -> dict:
    return {
        "arm": arm,
        "task_id": tid,
        "seed": int(seed),
        "timing_only": True,
        "success": False,
        "failure_reason": None,
        "exit_code": None,
        "batch_exit_code": None,
        "batch_id": batch_id,
        "batch_size": len(batch),
        "batch_targets": list(batch),
        "batch_timeout_s": timeout_s * len(batch),
        "batch_wall_seconds": None,
        "wall_seconds": None,
        "search_seconds": None,
        "modes_written": None,
        "best_affinity_kcal": None,
    }


def _validate_pdbqt_pose_file(pose_path: Path) -> tuple[int, float | None]:
    if not pose_path.is_file() or pose_path.is_symlink():
        raise ValueError(f"missing_pose_output: {pose_path.name}")
    poses = ce.parse_poses(pose_path)
    if not poses:
        raise ValueError(f"no_poses_in_output: {pose_path.name}")
    best_aff = None
    for atoms, aff in poses:
        if not atoms:
            raise ValueError(f"empty_pose_atoms: {pose_path.name}")
        for _, coords in atoms.values():
            if len(coords) != 3 or not all(math.isfinite(c) for c in coords):
                raise ValueError(f"nonfinite_pose_coords: {pose_path.name}")
        if best_aff is None and aff is not None and math.isfinite(aff):
            best_aff = float(aff)
    return len(poses), best_aff


def run_unidock_timing_batch(
    arm: str,
    batch: list[str],
    cases: dict[str, tuple[dict[str, Path], dict]],
    seed: int,
    bins: dict[str, str],
    timeout_s: int,
    batch_index: int,
) -> tuple[list[dict], dict]:
    """Run one Uni-Dock ``--gpu_batch`` timing-only batch with per-task failure accounting."""
    n = len(batch)
    if not n or plan_screen_batches(batch, cases, max_batch=n) != [batch]:
        raise ValueError("expected a single nonempty compatible batch")
    batch_id = f"{arm}:{seed}:{batch_index}:{batch[0]}"
    rows = {tid: _empty_timing_record(arm, tid, seed, batch_id, batch, timeout_s) for tid in batch}

    def fail_all(reason: str) -> tuple[list[dict], dict]:
        for r in rows.values():
            r["failure_reason"] = reason
        meta = {"batch_id": batch_id, "arm": arm, "seed": seed, "batch_size": n, "batch_wall_seconds": rows[batch[0]]["batch_wall_seconds"]}
        return [rows[t] for t in batch], meta

    paths0, box = cases[batch[0]]
    batch_timeout = timeout_s * n
    with tempfile.TemporaryDirectory(prefix=f"fd-scr-ud-{batch_index}-{seed}-") as tmp:
        stage = Path(tmp) / "ligands"
        out_dir = Path(tmp) / "out"
        stage.mkdir()
        out_dir.mkdir()
        staged: list[Path] = []
        for tid in batch:
            dst = stage / f"{tid}.pdbqt"
            shutil.copyfile(cases[tid][0]["ligand"], dst)
            staged.append(dst)
        argv = ext.build_unidock_batch_command(arm, bins, paths0["receptor"], staged, box, out_dir, seed)
        t0 = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=batch_timeout, check=False)
            exit_code = res.returncode
            stderr_tail = (res.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = -1
        wall = round(time.perf_counter() - t0, 5)
        for r in rows.values():
            r["exit_code"] = exit_code
            r["batch_exit_code"] = exit_code
            r["batch_wall_seconds"] = wall
            r["wall_seconds"] = round(wall / n, 5)
        if timed_out:
            return fail_all(f"timeout_{batch_timeout}s_batch")
        if exit_code != 0:
            return fail_all(f"exit_{exit_code}: {stderr_tail.strip()[:160]}")

        expected = {f"{tid}_out.pdbqt": tid for tid in batch}
        produced = {p.name for p in out_dir.iterdir()}
        unexpected = sorted(produced - set(expected))
        unexpected_note = f"unexpected_batch_outputs: {','.join(unexpected)[:120]}" if unexpected else None
        for name, tid in expected.items():
            row = rows[tid]
            try:
                modes, best_aff = _validate_pdbqt_pose_file(out_dir / name)
            except Exception as exc:
                row["failure_reason"] = str(exc) if str(exc).startswith("missing_pose_output") else f"pose_validation: {exc}"
                continue
            row["modes_written"] = modes
            row["best_affinity_kcal"] = best_aff
            row["success"] = True
            if unexpected_note:
                row["batch_warning"] = unexpected_note
    meta = {
        "batch_id": batch_id,
        "arm": arm,
        "seed": seed,
        "batch_size": n,
        "batch_exit_code": exit_code,
        "batch_wall_seconds": wall,
    }
    return [rows[t] for t in batch], meta


def write_fd_screen_manifest(
    path: Path,
    batch: list[str],
    cases: dict[str, tuple[dict[str, Path], dict]],
    seed: int,
) -> None:
    """Write a ``fd-screen-manifest-v1`` JSON manifest for ``ferrumdock screen``."""
    tasks = []
    for tid in batch:
        paths, box = cases[tid]
        entry: dict = {
            "task_id": tid,
            "receptor": str(paths["receptor_manifest"]),
            "ligand": str(paths["ligand_manifest"]),
            "seed": int(seed),
        }
        if "box" in paths:
            entry["box_json"] = str(paths["box"])
        else:
            entry["box"] = {"center": list(box["center"]), "size": list(box["size"])}
        tasks.append(entry)
    payload = {"schema_version": FD_SCREEN_MANIFEST_SCHEMA, "tasks": tasks}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_ferrumdock_screen_batch(
    arm: str,
    batch: list[str],
    cases: dict[str, tuple[dict[str, Path], dict]],
    seed: int,
    bins: dict[str, str],
    timeout_s: int,
    batch_index: int,
    device_ordinal: int = 0,
) -> tuple[list[dict], dict]:
    """Run one ``ferrumdock screen`` resident CUDA batch with per-task accounting."""
    n = len(batch)
    if not n or plan_screen_batches(batch, cases, max_batch=n) != [batch]:
        raise ValueError("expected a single nonempty compatible batch")
    batch_id = f"{arm}:{seed}:{batch_index}:{batch[0]}"
    rows = {tid: _empty_timing_record(arm, tid, seed, batch_id, batch, timeout_s) for tid in batch}
    for row in rows.values():
        row['mc_warps_override'] = os.environ.get('FD_CUDA_MC_WARPS_PER_BLOCK', 'auto')

    def fail_all(reason: str, exit_code: int | None = None, wall: float | None = None) -> tuple[list[dict], dict]:
        for r in rows.values():
            if exit_code is not None:
                r["exit_code"] = exit_code
                r["batch_exit_code"] = exit_code
            if wall is not None:
                r["batch_wall_seconds"] = wall
                r["wall_seconds"] = round(wall / n, 5)
            r["failure_reason"] = reason
        meta = {"batch_id": batch_id, "arm": arm, "seed": seed, "batch_size": n, "batch_exit_code": exit_code, "batch_wall_seconds": wall}
        return [rows[t] for t in batch], meta

    batch_timeout = timeout_s * n
    with tempfile.TemporaryDirectory(prefix=f"fd-scr-cuda-{batch_index}-{seed}-") as tmp:
        tmp_dir = Path(tmp)
        manifest_file = tmp_dir / "screen_manifest.json"
        out_dir = tmp_dir / "out"
        write_fd_screen_manifest(manifest_file, batch, cases, seed)
        argv = build_ferrumdock_screen_command(arm, bins["ferrumdock"], manifest_file, out_dir, seed, device_ordinal=device_ordinal)
        t0 = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=batch_timeout, check=False)
            exit_code = res.returncode
            stderr_tail = (res.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = -1
        wall = round(time.perf_counter() - t0, 5)
        for r in rows.values():
            r["exit_code"] = exit_code
            r["batch_exit_code"] = exit_code
            r["batch_wall_seconds"] = wall
            r["wall_seconds"] = round(wall / n, 5)
        if timed_out:
            return fail_all(f"timeout_{batch_timeout}s_batch", exit_code=-1, wall=wall)
        if exit_code not in (0, 1):
            return fail_all(f"exit_{exit_code}: {stderr_tail.strip()[:160]}", exit_code=exit_code, wall=wall)

        summary_tsv = out_dir / "batch_summary.tsv"
        batch_manifest_path = out_dir / "batch_manifest.json"
        if not summary_tsv.is_file() or not batch_manifest_path.is_file():
            return fail_all(f"missing_batch_artifacts_exit_{exit_code}", exit_code=exit_code, wall=wall)

        try:
            batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
            cfg = batch_manifest.get("configuration") if isinstance(batch_manifest, dict) else None
            if not isinstance(cfg, dict) or cfg.get("backend") != "cuda" or cfg.get("resident_mc") is not True:
                return fail_all("unexpected_execution_mode_in_batch_manifest", exit_code=exit_code, wall=wall)
            if arm == ORDERED_ARM and (cfg.get('ordered_pair_gradients') is not True
                                       or cfg.get('cuda_mapping') != 'ordered-pair-warp4-per-chain'
                                       or cfg.get('max_inflight') != 16):
                return fail_all('unexpected_ordered_pair_policy', exit_code=exit_code, wall=wall)
            if arm in SLOT_ARMS:
                width, dynamic = SLOT_ARMS[arm]
                if cfg.get('max_inflight') != width or cfg.get('dynamic_slots') is not dynamic:
                    return fail_all('unexpected_slot_policy_in_batch_manifest', exit_code=exit_code, wall=wall)
        except (OSError, ValueError) as exc:
            return fail_all(f"invalid_batch_manifest: {exc}", exit_code=exit_code, wall=wall)

        with summary_tsv.open("r", encoding="utf-8", newline="") as f:
            tsv_rows = {}
            for record in csv.DictReader(f, delimiter="\t"):
                key = record.get("task_id")
                if key not in rows or key in tsv_rows:
                    return fail_all("invalid_batch_task_identity", exit_code, wall)
                tsv_rows[key] = record

        for tid in batch:
            row = rows[tid]
            trow = tsv_rows.get(tid)
            if trow is None:
                row["failure_reason"] = "missing_task_in_batch_summary"
                continue
            task_manifest = out_dir / "tasks" / tid / "manifest.json"
            row["search_seconds"] = ext.read_search_seconds(task_manifest, row)
            if trow.get("status") != "completed":
                kind = (trow.get("failure_kind") or "failed").strip()
                msg = (trow.get("message") or "").strip()[:120]
                row["failure_reason"] = f"{kind}: {msg}" if msg else kind
                continue
            pose_path = out_dir / "tasks" / tid / "poses.pdbqt"
            try:
                modes, best_aff = _validate_pdbqt_pose_file(pose_path)
            except Exception as exc:
                row["failure_reason"] = str(exc) if str(exc).startswith("missing_pose_output") else f"pose_validation: {exc}"
                continue
            row["modes_written"] = modes
            row["poses_sha256"] = _sha256(pose_path)
            if best_aff is not None:
                row["best_affinity_kcal"] = best_aff
            else:
                score_raw = (trow.get("best_reported_score") or "").strip()
                if score_raw and score_raw != "NA":
                    try:
                        val = float(score_raw)
                        if math.isfinite(val):
                            row["best_affinity_kcal"] = val
                    except ValueError:
                        pass
            row["success"] = True

    meta = {
        "batch_id": batch_id,
        "arm": arm,
        "seed": seed,
        "batch_size": n,
        "batch_exit_code": exit_code,
        "batch_wall_seconds": wall,
        "batch_manifest": {
            "total_ms": batch_manifest.get("total_ms"),
            "max_inflight": cfg.get("max_inflight"),
            "dynamic_slots": cfg.get("dynamic_slots"),
            "accounting": batch_manifest.get("accounting"),
            "grid_cache": batch_manifest.get("grid_cache"),
            "batches": batch_manifest.get("batches"),
            "stage_timing_ms": batch_manifest.get("stage_timing_ms"),
        },
    }
    return [rows[t] for t in batch], meta


def validate_no_duplicate_records(records: list[dict]) -> None:
    """Reject duplicate ``(arm, seed, task_id)`` records."""
    seen: set[tuple[str, int, str]] = set()
    for row in records:
        key = (str(row["arm"]), int(row["seed"]), str(row["task_id"]))
        if key in seen:
            raise ValueError(f"duplicate benchmark record for {key[0]}:{key[1]}:{key[2]}")
        seen.add(key)


def summarize_arm(records: list[dict]) -> dict:
    """Aggregate timing-only metrics for one arm, retaining all failures in denominators."""
    validate_no_duplicate_records(records)
    n = len(records)
    overrides = {r.get('mc_warps_override') for r in records}
    if len(overrides) > 1:
        raise ValueError('cannot mix MC warp overrides in one timing arm')
    completed = [r for r in records if r.get("success")]
    failed = [r for r in records if not r.get("success")]
    walls = [float(r["wall_seconds"]) for r in records if r.get("wall_seconds") is not None]
    search_secs = [float(r["search_seconds"]) for r in completed if r.get("search_seconds") is not None]
    batches: dict[str, float] = {}
    for r in records:
        bid = r.get("batch_id")
        bw = r.get("batch_wall_seconds")
        if bid and bw is not None and bid not in batches:
            batches[bid] = float(bw)
    total_batch_wall = round(sum(batches.values()), 5) if batches else round(sum(walls), 5)
    failure_counts: dict[str, int] = {}
    for r in failed:
        reason = (r.get("failure_reason") or "unknown").split(":", 1)[0]
        failure_counts[reason] = failure_counts.get(reason, 0) + 1
    return {
        "n_tasks": n,
        "mc_warps_override": next(iter(overrides), None),
        "n_completed": len(completed),
        "n_failed": len(failed),
        "completion_rate_pct": round(100.0 * len(completed) / n, 2) if n else 0.0,
        "batch_wall_seconds_total": total_batch_wall,
        "mean_task_wall_seconds": round(statistics.mean(walls), 5) if walls else None,
        "median_task_wall_seconds": round(statistics.median(walls), 5) if walls else None,
        "p95_task_wall_seconds": round(ext.percentile(walls, 0.95), 5) if walls else None,
        "median_search_seconds": round(statistics.median(search_secs), 5) if search_secs else None,
        "completed_tasks_per_sec": round(len(completed) / total_batch_wall, 4) if total_batch_wall > 0 else None,
        "attempted_tasks_per_sec": round(n / total_batch_wall, 4) if total_batch_wall > 0 else None,
        "failure_counts": failure_counts,
    }


def aggregate_records(records: list[dict], arms_order: list[str]) -> dict:
    validate_no_duplicate_records(records)
    by_arm: dict[str, list[dict]] = {arm: [] for arm in arms_order}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)
    return {arm: summarize_arm(by_arm.get(arm, [])) for arm in arms_order}


def format_markdown(title: str, agg: dict[str, dict], arms_order: list[str], metadata: dict) -> str:
    lines = [
        f"# {title}",
        "",
        "Timing-only same-receptor screening comparison (no crystal pose reference; no RMSD claimed).",
        "",
        f"- **Manifest:** `{metadata.get('manifest_path', '')}` (`{metadata.get('n_targets', 0)}` distinct ligands)",
        f"- **Batch max size:** `{metadata.get('batch_max', 0)}` (`{metadata.get('n_batches', 0)}` batches)",
        f"- **Seeds:** `{metadata.get('seeds', [])}`",
        "",
        "| Arm | Tasks | Completed | Failed | Completion % | Total Batch Wall (s) | Mean Amortized (s) | P95 Amortized (s) | Median Search (s) | Completed Tasks/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def _fmt(v: float | None, digits: int = 3) -> str:
        return "—" if v is None else f"{v:.{digits}f}"

    for arm in arms_order:
        s = agg[arm]
        lines.append(
            f"| `{arm}` | {s['n_tasks']} | {s['n_completed']} | {s['n_failed']} | "
            f"{s['completion_rate_pct']:.2f}% | {_fmt(s['batch_wall_seconds_total'])} | "
            f"{_fmt(s['mean_task_wall_seconds'])} | {_fmt(s['p95_task_wall_seconds'])} | "
            f"{_fmt(s['median_search_seconds'])} | {_fmt(s['completed_tasks_per_sec'], 2)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--batch-max", type=int, default=ext.DEFAULT_BATCH_MAX)
    parser.add_argument("--timeout-s", type=int, default=ext.DEFAULT_TIMEOUT_S)
    parser.add_argument("--device-ordinal", type=int, default=0)
    parser.add_argument("--ferrumdock-bin", default="ferrumdock")
    parser.add_argument("--unidock-bin", default="unidock")
    parser.add_argument("--out-jsonl", required=True, type=Path)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--title", default="Same-Receptor Screening Timing Benchmark")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--gpu-lock", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu-lock-path", type=Path, default=ext.DEFAULT_GPU_LOCK)
    args = parser.parse_args(argv)

    if args.timeout_s <= 0 or args.device_ordinal < 0 or any(not 0 <= s <= 2**31 - 1 for s in args.seeds):
        parser.error("expected positive timeout, nonnegative device and seeds in 0..2^31-1")
    if args.device_ordinal and any(a in ext.UNIDOCK_BATCH_ARMS for a in args.arms):
        parser.error("use one assigned visible GPU at ordinal zero for Uni-Dock comparisons")
    target_ids, cases = load_screen_cases(args.manifest)
    batches = plan_screen_batches(target_ids, cases, max_batch=args.batch_max, require_single_group=True)
    bins = {"ferrumdock": args.ferrumdock_bin, "unidock": args.unidock_bin}

    records: list[dict] = []
    batch_metas: list[dict] = []
    if args.aggregate_only:
        if not args.out_jsonl.is_file():
            raise FileNotFoundError(f"--aggregate-only requires existing {args.out_jsonl}")
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        validate_no_duplicate_records(records)
        expected = {(arm, seed, tid): batch for arm in args.arms for seed in args.seeds
                    for batch in batches for tid in batch}
        if len(records) != len(expected) or any(
            expected.get((r['arm'], r['seed'], r['task_id'])) != r['batch_targets'] for r in records
        ):
            raise ValueError('partial or different screening plan')
    else:
        seen_arms = set()
        for arm in args.arms:
            if arm in seen_arms:
                raise ValueError(f"duplicate arm requested: {arm}")
            seen_arms.add(arm)
        if len(set(args.seeds)) != len(args.seeds):
            raise ValueError("duplicate seed requested")

        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with ext.gpu_lock(args.gpu_lock_path, args.gpu_lock):
            with args.out_jsonl.open("w", encoding="utf-8") as out_f:
                for seed in args.seeds:
                    for arm in args.arms:
                        for b_idx, batch in enumerate(batches):
                            if arm in FD_SCREEN_ARMS:
                                rows, meta = run_ferrumdock_screen_batch(
                                    arm, batch, cases, seed, bins, args.timeout_s, b_idx,
                                    device_ordinal=args.device_ordinal,
                                )
                            else:
                                rows, meta = run_unidock_timing_batch(
                                    arm, batch, cases, seed, bins, args.timeout_s, b_idx,
                                )
                            batch_metas.append(meta)
                            for r in rows:
                                out_f.write(json.dumps(r) + "\n")
                                records.append(r)
                            out_f.flush()

    agg = aggregate_records(records, args.arms)
    metadata = {
        "manifest_path": str(args.manifest),
        "n_targets": len(target_ids),
        "batch_max": args.batch_max,
        "n_batches": len(batches),
        "seeds": args.seeds,
        "timing_only": True,
    }
    if args.out_summary is not None:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps({"metadata": metadata, "arms": agg, "batches": batch_metas}, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_markdown(args.title, agg, args.arms, metadata), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
