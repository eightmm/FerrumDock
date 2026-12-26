#!/usr/bin/env python3
"""Full PB2-308 paired CPU docking benchmark across all 308 PoseBusters v2 targets.

Invoke with `data/local/pb-venv/bin/python` (RDKit 2026.9.3 + PoseBusters 0.6.5).

Protocol (strictly two-phase pre-label sealed):
  Phase 1 (Docking & Sealing):
    - Reads ONLY prepared docking inputs (`receptor_fdmol`, `ligand_fdmol`, `box_json`).
    - Never touches `ref_sdf` or `rec_pdb` during docking.
    - Runs `target/release/ferrumdock dock --backend cpu --scoring vina
      --policy-preset steric-cooperative-v1 --search-evaluation-budget 32768
      --num-modes 9 --cpu-threads 1` across 3 seeds (42, 43, 44) for 3 arms:
        A0_default:       --init-sampler random       --pose-ranking default
        A1_wide_core:     --init-sampler random       --pose-ranking empirical-core-v1
        A2_s05_wide_core: --init-sampler torsion-bank --pose-ranking empirical-core-v1
    - Seals every run's artifact SHA-256 digests (`poses.pdbqt`, `poses.sdf`, `scores.tsv`)
      into `sealed_docking_receipt.json` before Phase 2 starts.

  Phase 2 (Post-Seal Evaluation):
    - Computes chiral symmetry-aware heavy-atom RMSD (RDKit `useChirality=True`) and
      direct heavy-atom RMSD <= 2.0 A across Top-1..Top-9 against `ref_sdf`.
    - Computes PoseBusters 0.6.5 (`config='redock'`) validity on every Top-1 pose
      using `poses.sdf` (record 0), `ref_sdf`, and raw `*_protein.pdb`, reporting
      joint `Top-1 (sym RMSD <= 2.0 A & PB-valid)`.
    - Retains ALL 308 targets and ALL failures in denominators; computes 10,000-draw
      paired target-cluster bootstrap 95% CIs across:
        1. Full 308/308 roster (924 trials/arm)
        2. Clean 303/308 ligand-identity-matched subset (909 trials/arm)
        3. By receptor tier: strict-275, experimental-full-31, pocket-cropped-2
           (plus individual 7M31_TDR and 8F4J_PHO rows).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks/posebusters_v2"))
PB2_ROOT = REPO / "data/local/pb2-308-v1"
DEFAULT_MANIFEST = PB2_ROOT / "pb2_308_bench_2026-12-24/prepared_manifest.json"
DEFAULT_RUNS_DIR = PB2_ROOT / "pb2_308_bench_2026-12-24/runs"
DEFAULT_OUT_DIR = REPO / "benchmarks/results/pb2_308_cpu_bench_2026-12-24"

ARMS: list[tuple[str, list[str]]] = [
    ("A0_default", ["--init-sampler", "random", "--pose-ranking", "default"]),
    ("A1_wide_core", ["--init-sampler", "random", "--pose-ranking", "empirical-core-v1"]),
    ("A2_s05_wide_core", ["--init-sampler", "torsion-bank", "--pose-ranking", "empirical-core-v1"]),
]
ARM_NAMES = [a for a, _ in ARMS]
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


def load_manifest(manifest_path: Path) -> list[dict]:
    raw = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    if isinstance(raw, dict):
        items = raw.get("targets") or raw.get("entries") or raw.get("rows")
        if isinstance(items, dict):
            items = [{"target_id": k, **v} for k, v in sorted(items.items())]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported manifest format in {manifest_path}")
    if not items:
        raise ValueError(f"Empty target list in {manifest_path}")

    normalized = []
    for row in items:
        tid = str(row["target_id"])
        rec_fdmol = _resolve_path(row.get("receptor_fdmol") or row.get("receptor"), base_dir)
        lig_fdmol = _resolve_path(row.get("ligand_fdmol") or row.get("ligand"), base_dir)
        box_json = _resolve_path(row.get("box_json") or row.get("box"), base_dir)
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
        assert rec_fdmol and rec_fdmol.is_file(), f"Missing receptor_fdmol for {tid}: {rec_fdmol}"
        assert lig_fdmol and lig_fdmol.is_file(), f"Missing ligand_fdmol for {tid}: {lig_fdmol}"
        assert box_json and box_json.is_file(), f"Missing box_json for {tid}: {box_json}"
        assert ref_sdf and ref_sdf.is_file(), f"Missing ref_sdf for {tid}: {ref_sdf}"
        assert rec_pdb and rec_pdb.is_file(), f"Missing rec_pdb for {tid}: {rec_pdb}"

        normalized.append(
            {
                "target_id": tid,
                "receptor_fdmol": str(rec_fdmol),
                "ligand_fdmol": str(lig_fdmol),
                "box_json": str(box_json),
                "ref_sdf": str(ref_sdf),
                "rec_pdb": str(rec_pdb),
                "receptor_tier": str(row.get("receptor_tier", "unknown")),
                "receptor_scope": str(row.get("receptor_scope", "full")),
                "ligand_identity_match": bool(row.get("ligand_identity_match", True)),
                "charge_domain": row.get("charge_domain"),
            }
        )
    normalized.sort(key=lambda r: r["target_id"])
    return normalized


# ---------------- Phase 1: Pre-Label Sealed Docking ----------------


def run_dock_job(job: tuple) -> dict:
    fd_bin, tid, rec_fdmol, lig_fdmol, box_json, arm, extra_flags, seed, budget, runs_dir = job
    out_dir = Path(runs_dir) / tid / f"{arm}_s{seed}"
    poses_pdbqt = out_dir / "poses.pdbqt"
    poses_sdf = out_dir / "poses.sdf"
    scores_tsv = out_dir / "scores.tsv"
    meta_json = out_dir / "run_meta.json"

    if meta_json.is_file() and poses_pdbqt.is_file() and poses_sdf.is_file() and scores_tsv.is_file():
        saved = json.loads(meta_json.read_text())
        if saved.get("status") == "ok" and saved.get("budget") == budget:
            return saved

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(fd_bin),
        "dock",
        "--receptor",
        str(rec_fdmol),
        "--ligand",
        str(lig_fdmol),
        "--box-json",
        str(box_json),
        "--backend",
        "cpu",
        "--scoring",
        "vina",
        "--policy-preset",
        "steric-cooperative-v1",
        "--search-evaluation-budget",
        str(budget),
        "--num-modes",
        "9",
        "--cpu-threads",
        "1",
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        *extra_flags,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not poses_pdbqt.is_file() or not poses_sdf.is_file() or not scores_tsv.is_file():
            rec = {
                "target_id": tid,
                "arm": arm,
                "seed": seed,
                "budget": budget,
                "status": "dock_failed",
                "returncode": proc.returncode,
                "error": proc.stderr.strip()[-300:],
                "wall_ms": round(wall_ms, 2),
                "out_dir": str(out_dir),
            }
            meta_json.write_text(json.dumps(rec, indent=2) + "\n")
            return rec
        man = json.loads((out_dir / "manifest.json").read_text())
        rec = {
            "target_id": tid,
            "arm": arm,
            "seed": seed,
            "budget": budget,
            "status": "ok",
            "returncode": 0,
            "wall_ms": round(wall_ms, 2),
            "search_ms": round(float(man.get("timing_ms", {}).get("search_ms", 0.0)), 2),
            "grid_build_ms": round(float(man.get("timing_ms", {}).get("grid_build_ms", 0.0)), 2),
            "total_evaluations": int(man.get("effort", {}).get("total_evaluations", 0)),
            "modes_written": int(man.get("effort", {}).get("num_modes_written", 0)),
            "best_reported_score": float(man["poses"][0].get("reported_score", float("nan")))
            if man.get("poses")
            else float("nan"),
            "poses_pdbqt_sha256": sha256_file(poses_pdbqt),
            "poses_sdf_sha256": sha256_file(poses_sdf),
            "scores_tsv_sha256": sha256_file(scores_tsv),
            "out_dir": str(out_dir),
        }
        meta_json.write_text(json.dumps(rec, indent=2) + "\n")
        return rec
    except Exception as exc:
        rec = {
            "target_id": tid,
            "arm": arm,
            "seed": seed,
            "budget": budget,
            "status": "dock_failed",
            "returncode": -1,
            "error": repr(exc),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "out_dir": str(out_dir),
        }
        meta_json.write_text(json.dumps(rec, indent=2) + "\n")
        return rec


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


def _rmsd_matched(ref_xyz: list[tuple[float, float, float]], pred_xyz: list[tuple[float, float, float]], match: tuple[int, ...]) -> float:
    s = 0.0
    for ref_i, pred_i in enumerate(match):
        rx, ry, rz = ref_xyz[ref_i]
        px, py, pz = pred_xyz[pred_i]
        s += (rx - px) ** 2 + (ry - py) ** 2 + (rz - pz) ** 2
    return math.sqrt(s / len(match))


def eval_target_chunk(args: tuple) -> list[dict]:
    """Evaluate all 9 runs (3 arms x 3 seeds) for one target in a single worker."""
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
    # Cache matches per ligand topology (all 9 runs for a target share identical ligand graph)
    chiral_matches_cache: list[tuple[int, ...]] | None = None
    achiral_matches_cache: list[tuple[int, ...]] | None = None
    match_computed = False

    with tempfile.TemporaryDirectory(prefix=f"fd-eval-{tid}-") as tmp_s:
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
                        "top1_pb_valid": False if enable_pb else None,
                        "top1_pb_failed_checks": ["dock_failed"] if enable_pb else None,
                        "top1_joint_hit": False if enable_pb else None,
                    }
                )
                out_rows.append(row)
                continue

            out_dir = Path(rec["out_dir"])
            poses_sdf = out_dir / "poses.sdf"
            # Verify sealed digest before labeling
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
                # Diagnostic only: chiral match absent (non-identity-matched start ligand),
                # so strict chiral sym_hit stays 0.
                pm_no_h = Chem.RemoveHs(pred_mols[0], sanitize=False)
                pxyz = _coords_from_mol(pm_no_h)
                top1_achiral = round(min(_rmsd_matched(ref_xyz, pxyz, m) for m in achiral_matches_cache), 4)

            pb_valid = None
            pb_failed = None
            pb_rmsd_le_2 = None
            joint_hit = None
            cache_key = (tid, rec["arm"], rec["seed"], rec["poses_sdf_sha256"])
            if enable_pb and cached_pb and cache_key in cached_pb:
                pb_valid, pb_failed, pb_rmsd_le_2 = cached_pb[cache_key]
                joint_hit = bool(sym_hit == 1 and pb_valid)
            elif enable_pb and _WORKER_PB is not None:
                import run_posebusters_v2 as pb_mod

                top1_sdf = tmp_dir / f"{rec['arm']}_s{rec['seed']}_top1.sdf"
                top1_mol = Chem.Mol(pred_mols[0])
                try:
                    Chem.SanitizeMol(top1_mol)
                    top1_mol = Chem.AddHs(Chem.RemoveHs(top1_mol), addCoords=True)
                except Exception:
                    pass
                w = Chem.SDWriter(str(top1_sdf))
                w.write(top1_mol)
                w.close()
                try:
                    pb_rows = pb_mod._evaluate_pb_df(_WORKER_PB, top1_sdf, ref_sdf, rec_pdb)
                    pb_valid = bool(pb_rows[0]["pb_valid"])
                    pb_failed = list(pb_rows[0]["pb_failed_checks"])
                    pb_rmsd_le_2 = pb_rows[0].get("pb_rmsd_le_2")
                except Exception as exc:
                    pb_valid = False
                    pb_failed = [f"pb_error:{type(exc).__name__}"]
                joint_hit = bool(sym_hit == 1 and pb_valid)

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
                    "top1_pb_rmsd_le_2": pb_rmsd_le_2,
                    "top1_pb_failed_checks": pb_failed,
                    "top1_joint_hit": joint_hit,
                }
            )
            out_rows.append(row)
    return out_rows


# ---------------- Statistics & Reporting ----------------


def summarize_subset(
    label: str,
    targets: list[str],
    rows: list[dict],
    base_arm: str = "A0_default",
) -> dict:
    tset = set(targets)
    sub = [r for r in rows if r["target_id"] in tset]
    by_arm = {a: [r for r in sub if r["arm"] == a] for a in ARM_NAMES}

    def pt_map(arm: str, pred_fn) -> dict[str, list[int]]:
        m: dict[str, list[int]] = {t: [] for t in targets}
        for r in sorted(by_arm[arm], key=lambda x: (x["target_id"], x["seed"])):
            m[r["target_id"]].append(1 if pred_fn(r) else 0)
        return m

    def paired(arm: str, ref_arm: str, pred_fn) -> dict:
        pa = pt_map(arm, pred_fn)
        pb = pt_map(ref_arm, pred_fn)
        g = l = 0
        per_t = []
        n = 0
        for t in targets:
            dl = [a - b for a, b in zip(pa[t], pb[t], strict=True)]
            g += sum(1 for x in dl if x == 1)
            l += sum(1 for x in dl if x == -1)
            per_t.append((sum(dl), len(dl)))
            n += len(dl)
        return {
            "gains": g,
            "losses": l,
            "delta_pp": round(100.0 * (g - l) / n, 2) if n else 0.0,
            "ci95_pp": bootstrap_ci_pp(per_t),
        }

    base_med_ms = statistics.median(r["wall_ms"] for r in by_arm[base_arm]) if by_arm[base_arm] else 0.0
    arm_summaries = []
    for arm in ARM_NAMES:
        rs = by_arm[arm]
        n = len(rs)
        fails = sum(1 for r in rs if r["status"] != "ok")
        t1_sym = sum(1 for r in rs if r["status"] == "ok" and r["sym_first_hit"] == 1)
        t3_sym = sum(1 for r in rs if r["status"] == "ok" and 0 < r["sym_first_hit"] <= 3)
        t9_sym = sum(1 for r in rs if r["status"] == "ok" and 0 < r["sym_first_hit"] <= 9)
        t1_dir = sum(1 for r in rs if r["status"] == "ok" and r["direct_first_hit"] == 1)
        mrr_sym = (
            sum((1.0 / r["sym_first_hit"]) if (r["status"] == "ok" and r["sym_first_hit"] > 0) else 0.0 for r in rs) / n
            if n
            else 0.0
        )
        pb_enabled = any(r.get("top1_pb_valid") is not None for r in rs)
        t1_pb = sum(1 for r in rs if r["status"] == "ok" and r.get("top1_pb_valid") is True) if pb_enabled else None
        t1_joint = sum(1 for r in rs if r["status"] == "ok" and r.get("top1_joint_hit") is True) if pb_enabled else None
        med_ms = statistics.median(r["wall_ms"] for r in rs) if rs else 0.0
        mean_ms = statistics.mean(r["wall_ms"] for r in rs) if rs else 0.0
        tot_s = sum(r["wall_ms"] for r in rs) / 1000.0
        ovhd = 100.0 * (med_ms - base_med_ms) / base_med_ms if base_med_ms > 0 else 0.0

        rec = {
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
            "top1_pb_valid": t1_pb,
            "top1_pb_valid_pct": round(100.0 * t1_pb / n, 2) if (pb_enabled and n and t1_pb is not None) else None,
            "top1_joint": t1_joint,
            "top1_joint_pct": round(100.0 * t1_joint / n, 2) if (pb_enabled and n and t1_joint is not None) else None,
            "median_wall_ms": round(med_ms, 1),
            "mean_wall_ms": round(mean_ms, 1),
            "sum_cpu_s": round(tot_s, 1),
            "wall_overhead_pct": round(ovhd, 2),
            "vs_A0_sym": paired(arm, "A0_default", lambda r: r["status"] == "ok" and r["sym_first_hit"] == 1),
            "vs_A1_sym": paired(arm, "A1_wide_core", lambda r: r["status"] == "ok" and r["sym_first_hit"] == 1),
        }
        if pb_enabled:
            rec["vs_A0_joint"] = paired(arm, "A0_default", lambda r: r["status"] == "ok" and r.get("top1_joint_hit") is True)
            rec["vs_A1_joint"] = paired(arm, "A1_wide_core", lambda r: r["status"] == "ok" and r.get("top1_joint_hit") is True)
        arm_summaries.append(rec)

    return {"label": label, "num_targets": len(targets), "arms": arm_summaries}


def top_target_swaps(targets: list[str], rows: list[dict], arm: str, ref_arm: str, metric: str = "sym_first_hit") -> tuple[list[dict], list[dict]]:
    by_t: dict[str, dict[str, int]] = {t: {arm: 0, ref_arm: 0} for t in targets}
    for r in rows:
        if r["target_id"] not in by_t or r["arm"] not in (arm, ref_arm):
            continue
        hit = (
            (r["status"] == "ok" and r.get("top1_joint_hit") is True)
            if metric == "top1_joint_hit"
            else (r["status"] == "ok" and r[metric] == 1)
        )
        if hit:
            by_t[r["target_id"]][r["arm"]] += 1
    deltas = [
        {"target_id": t, "arm_hits": v[arm], "ref_hits": v[ref_arm], "delta": v[arm] - v[ref_arm]}
        for t, v in by_t.items()
        if v[arm] != v[ref_arm]
    ]
    wins = sorted([d for d in deltas if d["delta"] > 0], key=lambda d: (-d["delta"], d["target_id"]))[:15]
    losses = sorted([d for d in deltas if d["delta"] < 0], key=lambda d: (d["delta"], d["target_id"]))[:15]
    return wins, losses


def print_table(sub: dict) -> None:
    print(f"\n=== {sub['label']} (targets={sub['num_targets']}) ===")
    print(
        f"{'Arm':18s} | {'T1sym':>5s} {'%':>6s} {'T3':>4s} {'T9':>4s} {'MRR':>6s} | "
        f"{'Joint':>5s} {'%':>6s} {'PB%':>6s} | {'Med ms':>7s} {'Ovhd%':>6s} | "
        f"{'vs A0 sym (G/L, d pp, CI95)':>29s} | {'vs A0 joint':>22s}"
    )
    print("-" * 145)
    for r in sub["arms"]:
        c = r["vs_A0_sym"]
        j_str = f"{r['top1_joint']:5d} {r['top1_joint_pct']:6.2f} {r['top1_pb_valid_pct']:6.2f}" if r["top1_joint"] is not None else "    -      -      -"
        jc = r.get("vs_A0_joint")
        jc_str = f"{jc['gains']:2d}/{jc['losses']:<2d} {jc['delta_pp']:+5.2f} [{jc['ci95_pp'][0]:+5.2f},{jc['ci95_pp'][1]:+5.2f}]" if jc else "-"
        print(
            f"{r['arm']:18s} | {r['top1_sym']:5d} {r['top1_sym_pct']:6.2f} {r['top3_sym']:4d} {r['top9_sym']:4d} {r['mrr_sym']:6.4f} | "
            f"{j_str} | {r['median_wall_ms']:7.1f} {r['wall_overhead_pct']:+6.1f} | "
            f"{c['gains']:3d}/{c['losses']:<3d} {c['delta_pp']:+6.2f} [{c['ci95_pp'][0]:+5.2f},{c['ci95_pp'][1]:+5.2f}] | {jc_str}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/ferrumdock")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-pb", action="store_true")
    parser.add_argument("--reuse-pb", action="store_true", help="Reuse cached PoseBusters checks from existing rows.json when poses_sdf_sha256 matches exactly")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    targets = load_manifest(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    binary_sha = sha256_file(args.binary)
    print(
        f"[PB2-308] loaded manifest={args.manifest} sha256={manifest_sha[:12]} targets={len(targets)} "
        f"seeds={seeds} arms={ARM_NAMES} workers={args.workers}",
        flush=True,
    )

    # -------- Phase 1: Pre-label sealed docking --------
    jobs = [
        (
            args.binary,
            t["target_id"],
            t["receptor_fdmol"],
            t["ligand_fdmol"],
            t["box_json"],
            arm,
            flags,
            seed,
            args.budget,
            args.runs_dir,
        )
        for t in targets
        for seed in seeds
        for arm, flags in ARMS
    ]
    t0 = time.perf_counter()
    dock_recs: list[dict] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(run_dock_job, jobs):
            dock_recs.append(rec)
            done += 1
            if done % 250 == 0 or done == len(jobs):
                fails = sum(1 for r in dock_recs if r["status"] != "ok")
                print(
                    f"[Phase 1 docking] {done}/{len(jobs)} elapsed={time.perf_counter()-t0:.1f}s fails={fails}",
                    flush=True,
                )
    dock_wall_s = time.perf_counter() - t0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sealed_path = args.out_dir / "sealed_docking_receipt.json"
    sealed_path.write_text(
        json.dumps(
            {
                "manifest_path": str(args.manifest),
                "manifest_sha256": manifest_sha,
                "binary_path": str(args.binary),
                "binary_sha256": binary_sha,
                "seeds": seeds,
                "budget": args.budget,
                "arms": {a: f for a, f in ARMS},
                "dock_wall_s": round(dock_wall_s, 2),
                "total_runs": len(dock_recs),
                "dock_failures": sum(1 for r in dock_recs if r["status"] != "ok"),
                "records": dock_recs,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[Phase 1 SEALED] wrote {sealed_path} ({len(dock_recs)} runs, wall={dock_wall_s:.1f}s)", flush=True)

    # -------- Phase 2: Post-seal RDKit chiral symmetry RMSD + PoseBusters --------
    enable_pb = not args.skip_pb
    pb_ver = None
    if enable_pb:
        import posebusters

        pb_ver = posebusters.__version__
    import rdkit

    cached_pb: dict[tuple[str, str, int, str], tuple[bool, list[str], bool | None]] = {}
    if args.reuse_pb and (args.out_dir / "rows.json").is_file():
        for old in json.loads((args.out_dir / "rows.json").read_text()):
            if old.get("status") == "ok" and old.get("top1_pb_valid") is not None and old.get("poses_sdf_sha256"):
                cached_pb[(old["target_id"], old["arm"], int(old["seed"]), old["poses_sdf_sha256"])] = (
                    bool(old["top1_pb_valid"]),
                    list(old.get("top1_pb_failed_checks") or []),
                    old.get("top1_pb_rmsd_le_2"),
                )
        print(f"[Phase 2] loaded {len(cached_pb)} SHA-256-verified cached PoseBusters records", flush=True)

    by_tid: dict[str, list[dict]] = {}
    for rec in dock_recs:
        by_tid.setdefault(rec["target_id"], []).append(rec)

    eval_jobs = [
        (
            t,
            by_tid[t["target_id"]],
            enable_pb,
            {k: v for k, v in cached_pb.items() if k[0] == t["target_id"]},
        )
        for t in targets
    ]
    t1 = time.perf_counter()
    eval_rows: list[dict] = []
    done_t = 0
    need_pb_worker = enable_pb and len(cached_pb) < len(dock_recs)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_eval_worker, initargs=(need_pb_worker,)
    ) as ex:
        for chunk in ex.map(eval_target_chunk, eval_jobs):
            eval_rows.extend(chunk)
            done_t += 1
            if done_t % 50 == 0 or done_t == len(eval_jobs):
                print(
                    f"[Phase 2 eval] {done_t}/{len(eval_jobs)} targets elapsed={time.perf_counter()-t1:.1f}s",
                    flush=True,
                )
    eval_wall_s = time.perf_counter() - t1

    # Stratified subsets
    all_tids = [t["target_id"] for t in targets]
    clean_tids = [t["target_id"] for t in targets if t["ligand_identity_match"]]
    mismatch_tids = [t["target_id"] for t in targets if not t["ligand_identity_match"]]
    tier_buckets: dict[str, list[str]] = {}
    for t in targets:
        tier_buckets.setdefault(t["receptor_tier"], []).append(t["target_id"])

    subsets = [
        summarize_subset("full_308", all_tids, eval_rows),
        summarize_subset("clean_identity_matched", clean_tids, eval_rows),
    ]
    for tier_name in sorted(tier_buckets.keys()):
        subsets.append(summarize_subset(f"tier_{tier_name}", tier_buckets[tier_name], eval_rows))
        # Also clean-only within tier if mismatches occur in it
        tier_clean = [tid for tid in tier_buckets[tier_name] if tid in set(clean_tids)]
        if len(tier_clean) != len(tier_buckets[tier_name]):
            subsets.append(summarize_subset(f"tier_{tier_name}_clean", tier_clean, eval_rows))

    # Individual pocket-cropped targets
    pocket_rows = {}
    for tid in tier_buckets.get("pocket-cropped-2", []):
        pocket_rows[tid] = [r for r in eval_rows if r["target_id"] == tid]

    swaps = {
        "A1_vs_A0_sym": dict(zip(["top_wins", "top_losses"], top_target_swaps(clean_tids, eval_rows, "A1_wide_core", "A0_default"))),
        "A2_vs_A0_sym": dict(zip(["top_wins", "top_losses"], top_target_swaps(clean_tids, eval_rows, "A2_s05_wide_core", "A0_default"))),
        "A2_vs_A1_sym": dict(zip(["top_wins", "top_losses"], top_target_swaps(clean_tids, eval_rows, "A2_s05_wide_core", "A1_wide_core"))),
    }
    if enable_pb:
        swaps["A1_vs_A0_joint"] = dict(
            zip(["top_wins", "top_losses"], top_target_swaps(clean_tids, eval_rows, "A1_wide_core", "A0_default", "top1_joint_hit"))
        )
        swaps["A2_vs_A0_joint"] = dict(
            zip(["top_wins", "top_losses"], top_target_swaps(clean_tids, eval_rows, "A2_s05_wide_core", "A0_default", "top1_joint_hit"))
        )

    for sub in subsets:
        print_table(sub)

    summary_out = {
        "manifest_path": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "binary_path": str(args.binary),
        "binary_sha256": binary_sha,
        "rdkit_version": rdkit.__version__,
        "posebusters_version": pb_ver,
        "seeds": seeds,
        "budget": args.budget,
        "arms": ARM_NAMES,
        "dock_wall_s": round(dock_wall_s, 2),
        "eval_wall_s": round(eval_wall_s, 2),
        "total_targets": len(all_tids),
        "clean_identity_matched_targets": len(clean_tids),
        "mismatched_identity_targets": mismatch_tids,
        "tier_counts": {k: len(v) for k, v in sorted(tier_buckets.items())},
        "subsets": subsets,
        "pocket_cropped_detail": pocket_rows,
        "swaps": swaps,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2) + "\n")
    (args.out_dir / "rows.json").write_text(json.dumps(eval_rows, indent=2) + "\n")
    print(f"\nWrote {args.out_dir / 'summary.json'} and {args.out_dir / 'rows.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
