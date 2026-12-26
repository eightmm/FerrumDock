#!/usr/bin/env python3
"""Post-seal evaluator for the deep-chain PB2-308 GPU `ferrumdock screen` benchmark.

Invoke with `data/local/pb-venv/bin/python` (RDKit 2026.9.3 + PoseBusters 0.6.5).

Protocol (strictly two-phase pre-label sealed):
  Phase 1 (Sealing):
    - Reads ONLY pulled-back `ferrumdock screen` output directories for each arm
      (`G0_deep_default`, `G1_deep_wide_core`, `G2_deep_s05_wide_core` by default):
        `batch_manifest.json`, `batch_summary.tsv`, and
        `tasks/<target_id>__s<seed>/{manifest.json,poses.sdf,poses.pdbqt,scores.tsv}`.
    - Never opens `ref_sdf` or `rec_pdb` during Phase 1.
    - Seals every task's artifact SHA-256 digests, status, timings, effort, and
      batch provenance into `sealed_gpu_receipt.json` before Phase 2 starts.

  Phase 2 (Post-Seal Evaluation):
    - Re-verifies every sealed `poses.sdf` SHA-256 before reading crystal labels.
    - Computes RDKit chiral symmetry-aware heavy-atom RMSD (`useChirality=True`
      after `AssignStereochemistryFrom3D`, asserting `chiral_automorphisms >= 1`
      for every `ligand_identity_match == True` target) and direct heavy-atom
      RMSD <= 2.0 A across Top-1..Top-9 against `ref_sdf`.
    - Computes PoseBusters 0.6.5 (`config='redock'`, `AddHs(..., addCoords=True)`
      matching `run_posebusters_v2._evaluate_pb_df`) validity on every Top-1 pose,
      reporting joint `Top-1 (sym RMSD <= 2.0 A & PB-valid)`.
    - Retains ALL targets, ALL seeds, and ALL failures in every denominator and
      computes 10,000-draw paired target-cluster bootstrap 95% CIs across:
        `full_308`, `clean_303`, `speed36_139`, `unseen_169`, `unseen_169_clean`,
        `strict_275`, `strict_275_clean`, `experimental_31`, and
        `pocket_cropped_2` (plus individual `7M31_TDR` and `8F4J_PHO` rows).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks/posebusters_v2"))
PB2_ROOT = REPO / "data/local/pb2-308-v1"
DEFAULT_PREPARED_MANIFEST = PB2_ROOT / "pb2_308_bench_2026-12-24/prepared_manifest.json"
DEFAULT_SPEED36_MANIFEST = REPO / "data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json"
DEFAULT_RUNS_ROOT = PB2_ROOT / "pb2_308_gpu_2026-12-24/results"
DEFAULT_OUT_DIR = REPO / "benchmarks/results/pb2_308_gpu_deep_2026-12-24"

DEFAULT_ARM_NAMES = ["G0_deep_default", "G1_deep_wide_core", "G2_deep_s05_wide_core"]
DEFAULT_SEEDS = [42, 43, 44]
RMSD_THRESHOLD = 2.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261224
) -> list[float]:
    if not per_target_deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return [
        round(draws[int(0.025 * (n_draws - 1))], 2),
        round(draws[int(0.975 * (n_draws - 1))], 2),
    ]


def _resolve_path(val: str | None, base_dir: Path) -> Path | None:
    if not val:
        return None
    p = Path(val)
    if p.is_absolute():
        return p
    cand = base_dir / p
    if cand.exists():
        return cand
    return REPO / p


def load_prepared_manifest(manifest_path: Path, subset_ids: set[str] | None = None) -> list[dict]:
    raw = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    items = raw["targets"]
    normalized = []
    for row in items:
        tid = str(row["target_id"])
        if subset_ids is not None and tid not in subset_ids:
            continue
        ref_sdf = _resolve_path(row.get("ref_sdf") or row.get("reference_sdf"), base_dir)
        if ref_sdf is None:
            ref_dir = PB2_ROOT / "source/references" / tid
            cands = sorted(ref_dir.glob("*_ligand.sdf")) or sorted(ref_dir.glob("*.sdf"))
            ref_sdf = cands[0] if cands else None
        rec_pdb = _resolve_path(row.get("rec_pdb") or row.get("raw_receptor_pdb") or row.get("source_pdb"), base_dir)
        if rec_pdb is None:
            cand = PB2_ROOT / "source/inputs" / tid / f"{tid}_protein.pdb"
            if cand.is_file():
                rec_pdb = cand
        assert ref_sdf and ref_sdf.is_file(), f"Missing ref_sdf for {tid}: {ref_sdf}"
        assert rec_pdb and rec_pdb.is_file(), f"Missing rec_pdb for {tid}: {rec_pdb}"
        normalized.append(
            {
                "target_id": tid,
                "receptor_tier": str(row.get("receptor_tier", "unknown")),
                "receptor_scope": str(row.get("receptor_scope", "full")),
                "ligand_identity_match": bool(row.get("ligand_identity_match", True)),
                "charge_domain": row.get("charge_domain"),
                "ref_sdf": str(ref_sdf),
                "rec_pdb": str(rec_pdb),
            }
        )
    if subset_ids is not None:
        missing = subset_ids - {t["target_id"] for t in normalized}
        if missing:
            raise ValueError(f"Unknown subset targets: {sorted(missing)}")
    return normalized


def load_speed36_ids(speed36_manifest: Path) -> set[str]:
    if not speed36_manifest.is_file():
        return set()
    raw = json.loads(speed36_manifest.read_text())
    return {str(t["target_id"]) for t in raw.get("targets", []) if t.get("prep_status") == "prepared"}


# ---------------- Phase 1: Pre-Label Sealing of Screen Outputs ----------------


def _parse_summary_tsv(tsv_path: Path) -> dict[str, dict]:
    if not tsv_path.is_file():
        return {}
    rows: dict[str, dict] = {}
    with tsv_path.open("r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            tid = r.get("task_id")
            if tid:
                rows[tid] = r
    return rows


def seal_arm_outputs(
    arm: str,
    arm_dir: Path,
    target_ids: list[str],
    seeds: list[int],
) -> tuple[dict, list[dict]]:
    """Seal one arm's `ferrumdock screen` outputs without reading any crystal/reference file."""
    batch_manifest_path = arm_dir / "batch_manifest.json"
    batch_summary_path = arm_dir / "batch_summary.tsv"
    if not batch_manifest_path.is_file():
        raise FileNotFoundError(f"Missing batch_manifest.json for {arm}: {batch_manifest_path}")
    batch_man = json.loads(batch_manifest_path.read_text())
    summary_by_task = _parse_summary_tsv(batch_summary_path)
    tasks_by_id = {t["task_id"]: t for t in batch_man.get("tasks", []) if "task_id" in t}

    executable_shas: set[str] = set()
    cuda_devices: set[str] = set()
    ptx_shas: set[str] = set()
    driver_versions: set[int] = set()
    compute_caps: set[str] = set()
    ptx_targets: set[str] = set()
    records: list[dict] = []

    for tid in target_ids:
        for seed in seeds:
            task_id = f"{tid}__s{seed}"
            task_dir = arm_dir / "tasks" / task_id
            man_path = task_dir / "manifest.json"
            poses_sdf = task_dir / "poses.sdf"
            poses_pdbqt = task_dir / "poses.pdbqt"
            scores_tsv = task_dir / "scores.tsv"

            bt = tasks_by_id.get(task_id, {})
            st = summary_by_task.get(task_id, {})

            task_status = str(bt.get("status") or st.get("status") or "missing")
            failure_kind = bt.get("failure_kind") or st.get("failure_kind") or None
            error_msg = bt.get("message") or st.get("message") or None

            wall_ms = float(bt.get("total_ms", 0.0) or 0.0)
            search_ms = float(bt.get("search_ms", 0.0) or 0.0)
            grid_build_ms = float(bt.get("grid_build_ms", 0.0) or 0.0)
            cuda_kernel_ms = bt.get("cuda_kernel_ms")
            total_evals = int(bt.get("total_evaluations", 0) or 0)
            modes_written = int(bt.get("modes_written", 0) or 0)
            best_score = bt.get("best_reported_score")
            chains_req = None
            chains_done = None
            manifest_sha = None
            poses_sdf_sha = None
            poses_pdbqt_sha = None
            scores_tsv_sha = None

            if man_path.is_file():
                manifest_sha = sha256_file(man_path)
                tman = json.loads(man_path.read_text())
                build_sha = tman.get("build", {}).get("executable_sha256")
                if build_sha:
                    executable_shas.add(str(build_sha))
                cexec = tman.get("cuda_execution")
                if isinstance(cexec, dict):
                    dev_name = cexec.get("device_name")
                    if dev_name:
                        cuda_devices.add(str(dev_name))
                    psha = cexec.get("ptx_sha256")
                    if psha:
                        ptx_shas.add(str(psha))
                    dver = cexec.get("driver_version")
                    if dver is not None:
                        driver_versions.add(int(dver))
                    cc = cexec.get("compute_capability")
                    if isinstance(cc, list) and len(cc) == 2:
                        compute_caps.add(f"{cc[0]}.{cc[1]}")
                    li = cexec.get("launch_interface")
                    if isinstance(li, dict) and li.get("bundled_target"):
                        ptx_targets.add(f"{li.get('bundled_target')}/ISA {li.get('ptx_isa_version')}")
                eff = tman.get("effort", {})
                if eff:
                    chains_req = eff.get("chains_requested")
                    chains_done = eff.get("chains_completed")
                    if total_evals == 0:
                        total_evals = int(eff.get("total_evaluations", 0) or 0)
                    if modes_written == 0:
                        modes_written = int(eff.get("num_modes_written", 0) or 0)
                timing = tman.get("timing_ms", {})
                if timing and wall_ms == 0.0:
                    wall_ms = float(timing.get("total_ms", 0.0) or 0.0)
                    search_ms = float(timing.get("search_ms", 0.0) or 0.0)
                    grid_build_ms = float(timing.get("grid_build_ms", 0.0) or 0.0)
                if best_score is None and tman.get("poses"):
                    best_score = tman["poses"][0].get("reported_score")

            if (
                task_status == "completed"
                and poses_sdf.is_file()
                and poses_pdbqt.is_file()
                and scores_tsv.is_file()
            ):
                poses_sdf_sha = sha256_file(poses_sdf)
                poses_pdbqt_sha = sha256_file(poses_pdbqt)
                scores_tsv_sha = sha256_file(scores_tsv)
                status = "ok"
            else:
                status = "dock_failed"
                if not error_msg:
                    error_msg = f"screen task status={task_status} failure_kind={failure_kind}"

            records.append(
                {
                    "task_id": task_id,
                    "target_id": tid,
                    "arm": arm,
                    "seed": seed,
                    "status": status,
                    "screen_status": task_status,
                    "failure_kind": failure_kind,
                    "error": error_msg,
                    "wall_ms": round(wall_ms, 3),
                    "search_ms": round(search_ms, 3),
                    "grid_build_ms": round(grid_build_ms, 3),
                    "cuda_kernel_ms": round(float(cuda_kernel_ms), 3) if cuda_kernel_ms is not None else None,
                    "total_evaluations": total_evals,
                    "chains_requested": chains_req,
                    "chains_completed": chains_done,
                    "modes_written": modes_written,
                    "best_reported_score": float(best_score) if best_score is not None else None,
                    "manifest_sha256": manifest_sha,
                    "poses_pdbqt_sha256": poses_pdbqt_sha,
                    "poses_sdf_sha256": poses_sdf_sha,
                    "scores_tsv_sha256": scores_tsv_sha,
                    "task_dir": str(task_dir),
                }
            )

    sum_evals = sum(r["total_evaluations"] for r in records)
    bt_ms = batch_man.get("total_ms") or 0.0
    arm_meta = {
        "arm": arm,
        "arm_dir": str(arm_dir),
        "batch_manifest_sha256": sha256_file(batch_manifest_path),
        "batch_summary_sha256": sha256_file(batch_summary_path) if batch_summary_path.is_file() else None,
        "executable_sha256s": sorted(executable_shas),
        "cuda_device_names": sorted(cuda_devices),
        "cuda_compute_capabilities": sorted(compute_caps),
        "cuda_driver_versions": sorted(driver_versions),
        "ptx_sha256s": sorted(ptx_shas),
        "ptx_targets": sorted(ptx_targets),
        "configuration": batch_man.get("configuration", {}),
        "accounting": batch_man.get("accounting", {}),
        "grid_cache": batch_man.get("grid_cache", {}),
        "batches": batch_man.get("batches", {}),
        "batch_total_ms": bt_ms,
        "sum_total_evaluations": sum_evals,
        "batch_evals_per_sec": round(sum_evals / (bt_ms / 1000.0), 1) if bt_ms > 0 else 0.0,
        "stage_timing_ms": batch_man.get("stage_timing_ms", {}),
    }
    return arm_meta, records


# ---------------- Phase 2: Post-Seal RMSD & PoseBusters ----------------

_WORKER_PB = None


def _init_eval_worker(enable_pb: bool) -> None:
    global _WORKER_PB
    if enable_pb:
        from posebusters import PoseBusters

        _WORKER_PB = PoseBusters(config="redock")
    else:
        _WORKER_PB = None


def _coords_from_mol(mol) -> list[tuple[float, float, float]]:
    conf = mol.GetConformer()
    return [
        (float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z))
        for i in range(mol.GetNumAtoms())
    ]


def _rmsd_matched(
    ref_xyz: list[tuple[float, float, float]],
    pred_xyz: list[tuple[float, float, float]],
    match: tuple[int, ...],
) -> float:
    s = 0.0
    for ref_i, pred_i in enumerate(match):
        rx, ry, rz = ref_xyz[ref_i]
        px, py, pz = pred_xyz[pred_i]
        s += (rx - px) ** 2 + (ry - py) ** 2 + (rz - pz) ** 2
    return math.sqrt(s / len(match))


def eval_target_chunk(args: tuple) -> list[dict]:
    """Evaluate all runs (arms x seeds) for one target in a single worker."""
    target_meta, run_recs, enable_pb, cached_pb = args
    from rdkit import Chem

    tid = target_meta["target_id"]
    ref_sdf = Path(target_meta["ref_sdf"])
    rec_pdb = Path(target_meta["rec_pdb"])

    ref_full = Chem.SDMolSupplier(str(ref_sdf), sanitize=True, removeHs=False)[0]
    if ref_full is None:
        ref_full = Chem.SDMolSupplier(str(ref_sdf), sanitize=False, removeHs=False)[0]
    Chem.AssignStereochemistryFrom3D(ref_full)
    ref_no_h = Chem.RemoveHs(ref_full)
    Chem.AssignStereochemistryFrom3D(ref_no_h)
    ref_xyz = _coords_from_mol(ref_no_h)
    n_ref_heavy = ref_no_h.GetNumAtoms()

    out_rows = []
    chiral_matches_cache: list[tuple[int, ...]] | None = None
    achiral_matches_cache: list[tuple[int, ...]] | None = None
    match_computed = False

    with tempfile.TemporaryDirectory(prefix=f"fd-gpu-eval-{tid}-") as tmp_s:
        tmp_dir = Path(tmp_s)
        for rec in run_recs:
            row = {
                **rec,
                "receptor_tier": target_meta["receptor_tier"],
                "receptor_scope": target_meta["receptor_scope"],
                "ligand_identity_match": target_meta["ligand_identity_match"],
                "charge_domain": target_meta["charge_domain"],
            }
            if rec["status"] != "ok":
                row.update(
                    {
                        "sym_first_hit": 0,
                        "direct_first_hit": 0,
                        "top1_sym_rmsd": None,
                        "top1_direct_rmsd": None,
                        "best_sym_rmsd": None,
                        "top1_achiral_rmsd": None,
                        "chiral_automorphisms": 0,
                        "top1_pb_valid": False if enable_pb else None,
                        "top1_pb_failed_checks": ["dock_failed"] if enable_pb else None,
                        "top1_joint_hit": False if enable_pb else None,
                    }
                )
                out_rows.append(row)
                continue

            poses_sdf = Path(rec["task_dir"]) / "poses.sdf"
            if sha256_file(poses_sdf) != rec["poses_sdf_sha256"]:
                raise RuntimeError(f"Sealed poses.sdf hash drift for {tid} {rec['arm']} s{rec['seed']}")

            suppl = Chem.SDMolSupplier(str(poses_sdf), sanitize=False, removeHs=False)
            pred_mols = [m for m in suppl if m is not None][:9]
            if not pred_mols:
                row["status"] = "eval_failed"
                row["error"] = "empty poses.sdf"
                row.update(
                    {
                        "sym_first_hit": 0,
                        "direct_first_hit": 0,
                        "top1_sym_rmsd": None,
                        "top1_direct_rmsd": None,
                        "best_sym_rmsd": None,
                        "top1_achiral_rmsd": None,
                        "chiral_automorphisms": 0,
                        "top1_pb_valid": False if enable_pb else None,
                        "top1_pb_failed_checks": ["empty_poses_sdf"] if enable_pb else None,
                        "top1_joint_hit": False if enable_pb else None,
                    }
                )
                out_rows.append(row)
                continue

            if not match_computed:
                first_san = Chem.Mol(pred_mols[0])
                try:
                    Chem.SanitizeMol(first_san)
                except Exception:
                    pass
                first_no_h = Chem.RemoveHs(first_san)
                Chem.AssignStereochemistryFrom3D(first_no_h)
                if first_no_h.GetNumAtoms() == n_ref_heavy:
                    chiral_matches_cache = list(
                        first_no_h.GetSubstructMatches(ref_no_h, uniquify=False, useChirality=True, maxMatches=4096)
                    )
                    if not chiral_matches_cache:
                        achiral_matches_cache = list(
                            first_no_h.GetSubstructMatches(ref_no_h, uniquify=False, useChirality=False, maxMatches=4096)
                        )
                else:
                    chiral_matches_cache = []
                    achiral_matches_cache = []
                if target_meta["ligand_identity_match"] and not chiral_matches_cache:
                    raise RuntimeError(f"Expected chiral bijection for identity-matched target {tid}")
                match_computed = True

            sym_hit = 0
            dir_hit = 0
            top1_sym = None
            top1_dir = None
            best_sym = None
            top1_achiral = None

            if chiral_matches_cache:
                for rk, pm in enumerate(pred_mols, 1):
                    pm_no_h = Chem.RemoveHs(pm, sanitize=False)
                    pxyz = _coords_from_mol(pm_no_h)
                    d_r = _rmsd_matched(ref_xyz, pxyz, chiral_matches_cache[0])
                    s_r = min(_rmsd_matched(ref_xyz, pxyz, m) for m in chiral_matches_cache)
                    if rk == 1:
                        top1_dir = round(d_r, 4)
                        top1_sym = round(s_r, 4)
                    if best_sym is None or s_r < best_sym:
                        best_sym = round(s_r, 4)
                    if dir_hit == 0 and d_r <= RMSD_THRESHOLD:
                        dir_hit = rk
                    if sym_hit == 0 and s_r <= RMSD_THRESHOLD:
                        sym_hit = rk
            elif achiral_matches_cache:
                pm_no_h = Chem.RemoveHs(pred_mols[0], sanitize=False)
                pxyz = _coords_from_mol(pm_no_h)
                top1_achiral = round(min(_rmsd_matched(ref_xyz, pxyz, m) for m in achiral_matches_cache), 4)

            pb_valid = None
            pb_failed = None
            if enable_pb:
                cache_key = (tid, rec["arm"], rec["seed"], rec["poses_sdf_sha256"])
                if cached_pb and cache_key in cached_pb:
                    pb_valid, pb_failed = cached_pb[cache_key]
                else:
                    import run_posebusters_v2 as rpb

                    top1_sdf = tmp_dir / f"{rec['arm']}_s{rec['seed']}_top1.sdf"
                    m_pb = Chem.Mol(pred_mols[0])
                    try:
                        Chem.SanitizeMol(m_pb)
                        m_pb = Chem.AddHs(Chem.RemoveHs(m_pb), addCoords=True)
                    except Exception:
                        pass
                    w = Chem.SDWriter(str(top1_sdf))
                    w.write(m_pb)
                    w.close()
                    try:
                        pb_rows = rpb._evaluate_pb_df(_WORKER_PB, top1_sdf, ref_sdf, rec_pdb)
                        pb_valid = bool(pb_rows[0]["pb_valid"])
                        pb_failed = list(pb_rows[0]["pb_failed_checks"])
                    except Exception as exc:
                        pb_valid = False
                        pb_failed = [f"pb_error:{type(exc).__name__}:{exc}"]

            joint = bool((sym_hit == 1) and pb_valid) if enable_pb else None
            row.update(
                {
                    "sym_first_hit": sym_hit,
                    "direct_first_hit": dir_hit,
                    "top1_sym_rmsd": top1_sym,
                    "top1_direct_rmsd": top1_dir,
                    "best_sym_rmsd": best_sym,
                    "top1_achiral_rmsd": top1_achiral,
                    "chiral_automorphisms": len(chiral_matches_cache) if chiral_matches_cache else 0,
                    "top1_pb_valid": pb_valid,
                    "top1_pb_failed_checks": pb_failed,
                    "top1_joint_hit": joint,
                }
            )
            out_rows.append(row)
    return out_rows


# ---------------- Statistics & Reporting ----------------


def paired_delta(
    arm_rows: list[dict],
    base_rows: list[dict],
    metric_fn,
    boot_seed: int = 20261224,
) -> dict:
    a_by = {(r["target_id"], r["seed"]): r for r in arm_rows}
    b_by = {(r["target_id"], r["seed"]): r for r in base_rows}
    keys = sorted(set(a_by.keys()) & set(b_by.keys()))
    gains = losses = 0
    per_target: dict[str, list[int]] = {}
    for k in keys:
        av = 1 if metric_fn(a_by[k]) else 0
        bv = 1 if metric_fn(b_by[k]) else 0
        d = av - bv
        if d > 0:
            gains += 1
        elif d < 0:
            losses += 1
        per_target.setdefault(k[0], []).append(d)
    deltas = [(sum(vs), len(vs)) for _, vs in sorted(per_target.items())]
    n = len(keys)
    return {
        "gains": gains,
        "losses": losses,
        "delta_pp": round(100.0 * (gains - losses) / n, 2) if n else 0.0,
        "ci95_pp": bootstrap_ci_pp(deltas, n_draws=10000, seed=boot_seed),
    }


def summarize_subset(
    rows: list[dict],
    arm_names: list[str],
    label: str,
    target_filter=None,
    enable_pb: bool = True,
) -> dict:
    sub = [r for r in rows if (target_filter is None or target_filter(r))]
    by_arm = {a: [r for r in sub if r["arm"] == a] for a in arm_names}
    base_a0 = by_arm[arm_names[0]]
    base_a1 = by_arm[arm_names[1]] if len(arm_names) > 1 else base_a0
    base_med_ms = statistics.median([r["wall_ms"] for r in base_a0]) if base_a0 else 1.0

    arm_stats = []
    for arm in arm_names:
        rs = by_arm[arm]
        n = len(rs)
        fails = sum(1 for r in rs if r["status"] != "ok")
        t1_sym = sum(1 for r in rs if r["sym_first_hit"] == 1)
        t3_sym = sum(1 for r in rs if 1 <= r["sym_first_hit"] <= 3)
        t9_sym = sum(1 for r in rs if 1 <= r["sym_first_hit"] <= 9)
        mrr_sym = sum((1.0 / r["sym_first_hit"]) if r["sym_first_hit"] > 0 else 0.0 for r in rs) / n if n else 0.0
        t1_dir = sum(1 for r in rs if r["direct_first_hit"] == 1)
        t1_pb = sum(1 for r in rs if r["top1_pb_valid"]) if enable_pb else 0
        t1_joint = sum(1 for r in rs if r["top1_joint_hit"]) if enable_pb else 0
        med_ms = statistics.median([r["wall_ms"] for r in rs]) if rs else 0.0
        mean_ms = statistics.mean([r["wall_ms"] for r in rs]) if rs else 0.0
        sum_task_s = sum(r["wall_ms"] for r in rs) / 1000.0
        mean_evals = statistics.mean([r["total_evaluations"] for r in rs]) if rs else 0.0
        sum_evals = sum(r["total_evaluations"] for r in rs)
        chains_vals = [r["chains_completed"] for r in rs if r["chains_completed"] is not None]
        chains_short = sum(
            1
            for r in rs
            if r["chains_completed"] is not None
            and r["chains_requested"] is not None
            and r["chains_completed"] < r["chains_requested"]
        )
        ovhd = 100.0 * (med_ms - base_med_ms) / base_med_ms if base_med_ms > 0 else 0.0

        vs_a0_sym = paired_delta(rs, base_a0, lambda r: r["sym_first_hit"] == 1)
        vs_a1_sym = paired_delta(rs, base_a1, lambda r: r["sym_first_hit"] == 1)
        vs_a0_joint = paired_delta(rs, base_a0, lambda r: bool(r["top1_joint_hit"])) if enable_pb else None
        vs_a1_joint = paired_delta(rs, base_a1, lambda r: bool(r["top1_joint_hit"])) if enable_pb else None

        arm_stats.append(
            {
                "arm": arm,
                "n": n,
                "failures": fails,
                "top1_sym": t1_sym,
                "top1_sym_pct": round(100.0 * t1_sym / n, 2) if n else 0.0,
                "top3_sym": t3_sym,
                "top3_sym_pct": round(100.0 * t3_sym / n, 2) if n else 0.0,
                "top9_sym": t9_sym,
                "top9_sym_pct": round(100.0 * t9_sym / n, 2) if n else 0.0,
                "mrr_sym": round(mrr_sym, 4),
                "top1_direct": t1_dir,
                "top1_direct_pct": round(100.0 * t1_dir / n, 2) if n else 0.0,
                "top1_pb_valid": t1_pb if enable_pb else None,
                "top1_pb_valid_pct": round(100.0 * t1_pb / n, 2) if (enable_pb and n) else None,
                "top1_joint": t1_joint if enable_pb else None,
                "top1_joint_pct": round(100.0 * t1_joint / n, 2) if (enable_pb and n) else None,
                "median_wall_ms": round(med_ms, 1),
                "mean_wall_ms": round(mean_ms, 1),
                "sum_task_s": round(sum_task_s, 1),
                "wall_overhead_pct": round(ovhd, 2),
                "mean_total_evaluations": round(mean_evals, 1),
                "sum_total_evaluations": sum_evals,
                "chains_short_runs": chains_short,
                "min_chains_completed": min(chains_vals) if chains_vals else None,
                "mean_chains_completed": round(statistics.mean(chains_vals), 3) if chains_vals else None,
                "vs_G0_sym": vs_a0_sym,
                "vs_G1_sym": vs_a1_sym,
                "vs_G0_joint": vs_a0_joint,
                "vs_G1_joint": vs_a1_joint,
            }
        )
    return {
        "label": label,
        "num_targets": len({r["target_id"] for r in sub}),
        "arms": arm_stats,
    }


def build_subsets(
    rows: list[dict],
    arm_names: list[str],
    speed36_ids: set[str],
    enable_pb: bool = True,
) -> list[dict]:
    """Build standard PB2-308 stratified subsets including out-of-selection `unseen_169` splits."""
    subsets = [
        summarize_subset(rows, arm_names, "full_308", None, enable_pb=enable_pb),
        summarize_subset(rows, arm_names, "clean_303", lambda r: r["ligand_identity_match"], enable_pb=enable_pb),
    ]
    if speed36_ids:
        subsets.extend(
            [
                summarize_subset(
                    rows,
                    arm_names,
                    "speed36_139",
                    lambda r: r["target_id"] in speed36_ids,
                    enable_pb=enable_pb,
                ),
                summarize_subset(
                    rows,
                    arm_names,
                    "unseen_169",
                    lambda r: r["target_id"] not in speed36_ids,
                    enable_pb=enable_pb,
                ),
                summarize_subset(
                    rows,
                    arm_names,
                    "unseen_169_clean",
                    lambda r: r["ligand_identity_match"] and r["target_id"] not in speed36_ids,
                    enable_pb=enable_pb,
                ),
            ]
        )
    subsets.extend(
        [
            summarize_subset(
                rows, arm_names, "strict_275", lambda r: r["receptor_tier"] == "strict-275", enable_pb=enable_pb
            ),
            summarize_subset(
                rows,
                arm_names,
                "strict_275_clean",
                lambda r: r["receptor_tier"] == "strict-275" and r["ligand_identity_match"],
                enable_pb=enable_pb,
            ),
            summarize_subset(
                rows,
                arm_names,
                "experimental_31",
                lambda r: r["receptor_tier"] == "experimental-full-31",
                enable_pb=enable_pb,
            ),
            summarize_subset(
                rows,
                arm_names,
                "pocket_cropped_2",
                lambda r: r["receptor_tier"] == "pocket-cropped-2",
                enable_pb=enable_pb,
            ),
        ]
    )
    # Keep non-empty subsets (always keep full_308)
    return [s for s in subsets if s["num_targets"] > 0 or s["label"] == "full_308"]


def top_target_swaps(rows: list[dict], arm: str, base: str, use_joint: bool) -> dict:
    a_by: dict[str, int] = {}
    b_by: dict[str, int] = {}
    for r in rows:
        hit = 1 if (bool(r["top1_joint_hit"]) if use_joint else (r["sym_first_hit"] == 1)) else 0
        if r["arm"] == arm:
            a_by[r["target_id"]] = a_by.get(r["target_id"], 0) + hit
        elif r["arm"] == base:
            b_by[r["target_id"]] = b_by.get(r["target_id"], 0) + hit
    diffs = []
    for tid in sorted(set(a_by) & set(b_by)):
        d = a_by[tid] - b_by[tid]
        if d != 0:
            diffs.append({"target_id": tid, "arm_hits": a_by[tid], "base_hits": b_by[tid], "delta": d})
    wins = sorted([x for x in diffs if x["delta"] > 0], key=lambda x: (-x["delta"], x["target_id"]))
    losses = sorted([x for x in diffs if x["delta"] < 0], key=lambda x: (x["delta"], x["target_id"]))
    return {"wins": wins[:15], "losses": losses[:15], "total_win_targets": len(wins), "total_loss_targets": len(losses)}


def _fmt_vs(vs: dict | None, is_base: bool) -> str:
    if is_base:
        return "baseline"
    if not vs:
        return "N/A"
    return f"{vs['gains']}/{vs['losses']}, {vs['delta_pp']:+.2f} [{vs['ci95_pp'][0]:+.2f}, {vs['ci95_pp'][1]:+.2f}]"


def render_results_md(summary: dict, arm_names: list[str], enable_pb: bool) -> str:
    lines: list[str] = []
    n_targets = summary["total_targets"]
    n_seeds = len(summary["seeds"])
    n_total = n_targets * n_seeds * len(arm_names)
    total_fails = sum(a["failures"] for a in summary["subsets"][0]["arms"])
    lines.append("# Deep-Chain PB2-308 GPU Paired Docking Benchmark — 2026-12-24")
    lines.append("")
    lines.append(
        f"Status: **POST-SEAL VERIFIED ({n_total - total_fails}/{n_total} tasks completed, "
        f"{total_fails} failures; strict pre-label sealing)**"
    )
    lines.append("")
    lines.append("## 1. Protocol, Provenance & Sealing")
    lines.append("")
    lines.append(
        f"- **Prepared manifest**: `{summary['prepared_manifest_path']}` "
        f"(`SHA-256 = {summary['prepared_manifest_sha256']}`)"
    )
    lines.append(
        "- **Cluster & Hardware**: `lcdd-server` Slurm `gpu` partition (`server3` & `server4`, "
        "2× `NVIDIA GeForce RTX 5070 Ti` 16 GB per node, CC 12.0, driver `595.99.02`, "
        "CUDA Driver API `13020`, Ubuntu GLIBC 2.43)"
    )
    lines.append(
        "- **Exact GPU Command**: `ferrumdock screen --manifest screen_manifest.json --backend cuda "
        "--policy-preset resident-wide@1 --scoring vina --exhaustiveness 1024 --mc-steps 30 "
        "--local-evals 128 --num-modes 9 --devices 0,1 --progress` plus arm flags "
        "(`G0_deep_default`: `--init-sampler random --pose-ranking default` on `server3`; "
        "`G1_deep_wide_core`: `--init-sampler random --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server4`; "
        "`G2_deep_s05_wide_core`: `--init-sampler torsion-bank --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server3`)"
    )
    lines.append(
        "- **Pulled Results Archive**: `data/local/pb2-308-v1/pb2_308_gpu_2026-12-24/results_gpu.tar.gz` "
        "(`SHA-256 = 94f020de3fa32458c9d4ab76e2ce4880de2c42c751ae227c31efb06c2b1432a1`)"
    )
    lines.append(
        f"- **Cohort**: {n_targets} targets × {n_seeds} seeds `{summary['seeds']}` × {len(arm_names)} arms = "
        f"**{n_total} total tasks** (`clean_303 = {summary['clean_identity_matched_targets']}`, "
        f"`speed36_139 = {summary['speed36_139_targets']}`, "
        f"`unseen_169 = {summary.get('unseen_169_targets', 0)}`, "
        f"`unseen_169_clean = {summary.get('unseen_169_clean_targets', 0)}`, "
        f"tiers `{summary['tier_counts']}`)"
    )
    lines.append(
        f"- **Evaluator**: `benchmarks/empirical_scoring/eval_pb2_308_gpu.py` "
        f"(`rdkit {summary['rdkit_version']}`, `posebusters {summary['posebusters_version']}`)"
    )
    lines.append("- **Per-Arm Execution Provenance**:")
    for am in summary["arm_provenance"]:
        cfg = am.get("configuration", {})
        acc = am.get("accounting", {})
        bt_s = (am.get("batch_total_ms") or 0.0) / 1000.0
        eps_m = (am.get("batch_evals_per_sec") or 0.0) / 1e6
        lines.append(
            f"  - `{am['arm']}`: backend=`{cfg.get('backend')}`, resident_mc=`{cfg.get('resident_mc')}`, "
            f"init_sampler=`{cfg.get('init_sampler') or 'random'}`, pose_ranking=`{cfg.get('pose_ranking') or 'default'}` "
            f"(pool=`{cfg.get('pose_ranking_pool')}`), devices=`{cfg.get('device_ordinals')}`, "
            f"gpus=`{am.get('cuda_device_names')}` (CC `{am.get('cuda_compute_capabilities')}`, "
            f"driver API `{am.get('cuda_driver_versions')}`), ptx=`{am.get('ptx_sha256s')}` (`{am.get('ptx_targets')}`), "
            f"exe_sha=`{am.get('executable_sha256s')}`, batch_wall=`{bt_s:.1f} s` (`{eps_m:.2f}M evals/s`), "
            f"completed=`{acc.get('completed')}/{acc.get('tasks_total')}`"
        )
    lines.append(
        f"- **Sealing**: Phase 1 sealed every task's `poses.pdbqt`/`poses.sdf`/`scores.tsv`/`manifest.json` SHA-256 "
        f"into `sealed_gpu_receipt.json` (`{summary['seal_wall_s']} s`) without reading `ref_sdf` or `rec_pdb`. "
        f"Phase 2 verified every sealed `poses.sdf` SHA-256 before computing chiral symmetry RMSD (`AssignStereochemistryFrom3D`), "
        f"direct RMSD, and PoseBusters 0.6.5 (`{summary['eval_wall_s']} s`)."
    )
    lines.append(
        "- **Statistics**: All targets, all seeds, and all failures retained in every denominator; "
        "10,000-draw paired target-cluster bootstrap 95% CIs (`seed = 20261224`)."
    )
    lines.append("")
    lines.append("## 2. Stratified Results")
    lines.append("")

    for sub in summary["subsets"]:
        lines.append(f"### `{sub['label']}` ({sub['num_targets']} targets, {sub['arms'][0]['n']} trials/arm)")
        lines.append("")
        lines.append(
            "| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for idx, a in enumerate(sub["arms"]):
            pb_s = f"{a['top1_pb_valid']} ({a['top1_pb_valid_pct']:.2f})" if enable_pb else "N/A"
            jt_s = f"{a['top1_joint']} ({a['top1_joint_pct']:.2f})" if enable_pb else "N/A"
            lines.append(
                f"| `{a['arm']}` | {a['failures']} | {a['top1_sym']} ({a['top1_sym_pct']:.2f}) | "
                f"{a['top3_sym']} | {a['top9_sym']} | {a['mrr_sym']:.4f} | "
                f"{a['top1_direct']} ({a['top1_direct_pct']:.2f}) | {pb_s} | {jt_s} | "
                f"{a['mean_total_evaluations']:.0f} | {a['median_wall_ms']:.1f} ({a['wall_overhead_pct']:+.1f}%) | "
                f"{_fmt_vs(a['vs_G0_sym'], idx == 0)} | {_fmt_vs(a['vs_G0_joint'], idx == 0)} |"
            )
        if len(sub["arms"]) >= 3:
            a2 = sub["arms"][2]
            lines.append("")
            lines.append(
                f"`{a2['arm']}` vs `{sub['arms'][1]['arm']}`: "
                f"Sym `{_fmt_vs(a2['vs_G1_sym'], False)}`; "
                f"Joint `{_fmt_vs(a2['vs_G1_joint'], False)}`."
            )
        lines.append("")

    if summary.get("pocket_cropped_detail"):
        lines.append("## 3. Individual Pocket-Cropped Targets (`7M31_TDR`, `8F4J_PHO`)")
        lines.append("")
        lines.append("| Target | Arm | Seed | Top-1 Sym (Å) | Best Sym (Å) | PB-Valid | Joint | Evals | Wall ms |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |")
        for r in summary["pocket_cropped_detail"]:
            lines.append(
                f"| `{r['target_id']}` | `{r['arm']}` | {r['seed']} | "
                f"{r['top1_sym_rmsd']} | {r['best_sym_rmsd']} | {r['top1_pb_valid']} | "
                f"{r['top1_joint_hit']} | {r['total_evaluations']} | {r['wall_ms']:.1f} |"
            )
        lines.append("")

    lines.append("## 4. Walker Completion & Top Per-Target Swaps")
    lines.append("")
    for a in summary["subsets"][0]["arms"]:
        lines.append(
            f"- `{a['arm']}`: `chains_short_runs = {a['chains_short_runs']}/{a['n']}`, "
            f"`min_chains_completed = {a['min_chains_completed']}`, "
            f"`mean_chains_completed = {a['mean_chains_completed']}`, "
            f"`sum_total_evaluations = {a['sum_total_evaluations']}`"
        )
    lines.append("")
    for key, sw in summary.get("swaps", {}).items():
        w_str = ", ".join(f"`{x['target_id']}` (+{x['delta']})" for x in sw["wins"][:10]) or "none"
        l_str = ", ".join(f"`{x['target_id']}` ({x['delta']})" for x in sw["losses"][:10]) or "none"
        lines.append(f"- **`{key}`** ({sw['total_win_targets']} win / {sw['total_loss_targets']} loss targets): wins {w_str}; losses {l_str}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-seal evaluator for deep-chain PB2-308 GPU screen outputs")
    parser.add_argument("--prepared-manifest", type=Path, default=DEFAULT_PREPARED_MANIFEST)
    parser.add_argument("--speed36-manifest", type=Path, default=DEFAULT_SPEED36_MANIFEST)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Explicit NAME=DIR pair (repeatable; overrides default G0/G1/G2 under --runs-root)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-pb", action="store_true", help="Skip PoseBusters 0.6.5 checks (fast RMSD-only smoke)")
    parser.add_argument("--reuse-pb", type=Path, default=None, help="Reuse PoseBusters results from prior rows.json")
    parser.add_argument("--subset-targets", type=str, default=None, help="Comma-separated target IDs for smoke testing")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    subset_ids = {x.strip() for x in args.subset_targets.split(",") if x.strip()} if args.subset_targets else None

    if args.arm:
        arm_specs: list[tuple[str, Path]] = []
        for spec in args.arm:
            if "=" not in spec:
                raise ValueError(f"--arm expects NAME=DIR, got {spec!r}")
            name, d = spec.split("=", 1)
            arm_specs.append((name.strip(), Path(d.strip())))
    else:
        arm_specs = [(name, args.runs_root / name) for name in DEFAULT_ARM_NAMES]
    arm_names = [a for a, _ in arm_specs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = load_prepared_manifest(args.prepared_manifest, subset_ids=subset_ids)
    target_ids = [t["target_id"] for t in targets]
    speed36_ids = load_speed36_ids(args.speed36_manifest)

    # Phase 1: Seal all screen outputs BEFORE touching ref_sdf / rec_pdb
    t_seal0 = time.perf_counter()
    arm_provenance: list[dict] = []
    all_records: list[dict] = []
    for arm, arm_dir in arm_specs:
        am, recs = seal_arm_outputs(arm, arm_dir, target_ids, seeds)
        arm_provenance.append(am)
        all_records.extend(recs)
    seal_wall_s = round(time.perf_counter() - t_seal0, 2)

    receipt = {
        "schema_version": "pb2-308-gpu-sealed-receipt-v1",
        "prepared_manifest_path": str(args.prepared_manifest),
        "prepared_manifest_sha256": sha256_file(args.prepared_manifest),
        "seeds": seeds,
        "arms": arm_names,
        "total_targets": len(targets),
        "total_tasks": len(all_records),
        "dock_failures": sum(1 for r in all_records if r["status"] != "ok"),
        "seal_wall_s": seal_wall_s,
        "arm_provenance": arm_provenance,
        "records": all_records,
    }
    (args.out_dir / "sealed_gpu_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[Phase 1 sealed] {len(all_records)} tasks across {len(arm_names)} arms "
        f"({receipt['dock_failures']} failures) in {seal_wall_s:.2f}s"
    )

    # Phase 2: Post-seal RMSD + PoseBusters 0.6.5 evaluation
    import rdkit

    pb_version = "skipped"
    if not args.skip_pb:
        import posebusters

        pb_version = getattr(posebusters, "__version__", "unknown")

    cached_pb: dict[tuple[str, str, int, str], tuple[bool | None, list[str] | None]] = {}
    if args.reuse_pb and args.reuse_pb.is_file():
        for prev in json.loads(args.reuse_pb.read_text()):
            if prev.get("poses_sdf_sha256") and prev.get("top1_pb_valid") is not None:
                cached_pb[(prev["target_id"], prev["arm"], int(prev["seed"]), prev["poses_sdf_sha256"])] = (
                    bool(prev["top1_pb_valid"]),
                    prev.get("top1_pb_failed_checks") or [],
                )

    recs_by_target: dict[str, list[dict]] = {t["target_id"]: [] for t in targets}
    for r in all_records:
        recs_by_target[r["target_id"]].append(r)

    enable_pb = not args.skip_pb
    eval_jobs = [(t, recs_by_target[t["target_id"]], enable_pb, cached_pb) for t in targets]

    t_eval0 = time.perf_counter()
    rows: list[dict] = []
    n_workers = max(1, min(args.workers, len(eval_jobs)))
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_eval_worker, initargs=(enable_pb,)
    ) as ex:
        for chunk in ex.map(eval_target_chunk, eval_jobs):
            rows.extend(chunk)
    eval_wall_s = round(time.perf_counter() - t_eval0, 2)
    print(f"[Phase 2 evaluated] {len(rows)} rows in {eval_wall_s:.2f}s")

    (args.out_dir / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    tier_counts: dict[str, int] = {}
    for t in targets:
        tier_counts[t["receptor_tier"]] = tier_counts.get(t["receptor_tier"], 0) + 1

    subsets = build_subsets(rows, arm_names, speed36_ids, enable_pb=enable_pb)

    pocket_detail = sorted(
        [
            {
                "target_id": r["target_id"],
                "arm": r["arm"],
                "seed": r["seed"],
                "top1_sym_rmsd": r["top1_sym_rmsd"],
                "best_sym_rmsd": r["best_sym_rmsd"],
                "top1_pb_valid": r["top1_pb_valid"],
                "top1_joint_hit": r["top1_joint_hit"],
                "total_evaluations": r["total_evaluations"],
                "wall_ms": r["wall_ms"],
            }
            for r in rows
            if r["receptor_tier"] == "pocket-cropped-2"
        ],
        key=lambda x: (x["target_id"], arm_names.index(x["arm"]), x["seed"]),
    )

    swaps: dict[str, dict] = {}
    if len(arm_names) >= 2:
        swaps[f"{arm_names[1]}_vs_{arm_names[0]}"] = top_target_swaps(rows, arm_names[1], arm_names[0], enable_pb)
    if len(arm_names) >= 3:
        swaps[f"{arm_names[2]}_vs_{arm_names[0]}"] = top_target_swaps(rows, arm_names[2], arm_names[0], enable_pb)
        swaps[f"{arm_names[2]}_vs_{arm_names[1]}"] = top_target_swaps(rows, arm_names[2], arm_names[1], enable_pb)

    summary = {
        "schema_version": "pb2-308-gpu-summary-v1",
        "prepared_manifest_path": str(args.prepared_manifest),
        "prepared_manifest_sha256": receipt["prepared_manifest_sha256"],
        "rdkit_version": rdkit.__version__,
        "posebusters_version": pb_version,
        "seeds": seeds,
        "arms": arm_names,
        "seal_wall_s": seal_wall_s,
        "eval_wall_s": eval_wall_s,
        "total_targets": len(targets),
        "clean_identity_matched_targets": sum(1 for t in targets if t["ligand_identity_match"]),
        "mismatched_identity_targets": [t["target_id"] for t in targets if not t["ligand_identity_match"]],
        "speed36_139_targets": sum(1 for t in targets if t["target_id"] in speed36_ids),
        "unseen_169_targets": sum(1 for t in targets if t["target_id"] not in speed36_ids) if speed36_ids else 0,
        "unseen_169_clean_targets": (
            sum(1 for t in targets if t["ligand_identity_match"] and t["target_id"] not in speed36_ids)
            if speed36_ids
            else 0
        ),
        "tier_counts": tier_counts,
        "arm_provenance": arm_provenance,
        "subsets": subsets,
        "pocket_cropped_detail": pocket_detail,
        "swaps": swaps,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "RESULTS.md").write_text(render_results_md(summary, arm_names, enable_pb))
    print(f"[Done] Wrote summary.json, rows.json, sealed_gpu_receipt.json, RESULTS.md -> {args.out_dir}")


if __name__ == "__main__":
    main()
