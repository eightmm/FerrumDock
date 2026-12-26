#!/usr/bin/env python3
"""Prepared-input external comparator benchmark harness for Panel v1 / Panel v2.

Runs FerrumDock CUDA resident search presets alongside AutoDock Vina 1.2.7 CPU,
Uni-Dock v1.2.0 GPU, and optional GNINA (--cnn_scoring none) on frozen prepared
target directories (receptor/ligand .fdmol + .pdbqt, box.json,
crystal_ligand_heavy.json). Reports both direct heavy-atom receptor-frame RMSD
and RDKit chirality-aware symmetry-corrected RMSD, retaining every failure and
timeout in planned denominators.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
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

# Chain count and per-chain proposal limit, not an energy-evaluation budget.
RESIDENT_SCHEDULES = {
    "fd_cuda_rmc_wide": (128, 15),
    "fd_cuda_rmc_high": (128, 30),
    "fd_cuda_rmc_128x120": (128, 120),
    "fd_cuda_rmc_384x40": (384, 40),
    "fd_cuda_rmc_512x30": (512, 30),
    "fd_cuda_rmc_1024x15": (1024, 15),
}
GPU_ARMS = (
    "fd_cuda_rmc_auto",
    *RESIDENT_SCHEDULES,
    "fd_cuda_rcsa",
    "unidock_gpu_balance",
    "unidock_gpu_detail",
)
CPU_ARMS = ("vina_cpu_exh8", "gnina_cnnoff")
# Opt-in: one Uni-Dock --gpu_batch process over many ligands sharing a receptor and box.
UNIDOCK_BATCH_ARMS = ("unidock_gpu_balance_batch", "unidock_gpu_detail_batch")
ALL_ARMS = GPU_ARMS + CPU_ARMS + UNIDOCK_BATCH_ARMS
DEFAULT_BATCH_MAX = 64
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

RMSD_THRESHOLD = 2.0
DEFAULT_TIMEOUT_S = 150
COMPLETION_RATE_DEFINITION = (
    "Completions per summed subprocess wall hour, including time spent in failed attempts. "
    "GPU attempts run serially. CPU attempts can overlap, so the sum does not measure elapsed lane time."
)
DEFAULT_GPU_LOCK = Path("/tmp/fd-gpu-bench.lock")

_VINA_WORKER_CODE = r"""
import json, sys
from vina import Vina
cfg = json.loads(sys.argv[1])
v = Vina(sf_name="vina", cpu=1, seed=int(cfg["seed"]), verbosity=0)
v.set_receptor(cfg["receptor"])
v.set_ligand_from_file(cfg["ligand"])
v.compute_vina_maps(center=cfg["center"], box_size=cfg["size"])
v.dock(exhaustiveness=int(cfg["exhaustiveness"]), n_poses=int(cfg["num_modes"]))
v.write_poses(cfg["out"], n_poses=int(cfg["num_modes"]), overwrite=True)
"""


def percentile(values: list[float], q: float) -> float | None:
    """Compute linear-interpolated percentile for q in [0, 1]."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def bootstrap_target_cluster_ci(
    target_rates: list[tuple[int, int]],
    n_draws: int = 10000,
    seed: int = 20261210,
) -> tuple[float, float] | None:
    """Target-clustered deterministic percentile 95% CI on overall hit fraction."""
    if not target_rates:
        return None
    rng = random.Random(seed)
    n = len(target_rates)
    draws: list[float] = []
    for _ in range(n_draws):
        hits = 0
        total = 0
        for _ in range(n):
            h, t = target_rates[rng.randrange(n)]
            hits += h
            total += t
        draws.append(hits / total if total else 0.0)
    draws.sort()
    lo = draws[int(0.025 * (n_draws - 1))]
    hi = draws[int(0.975 * (n_draws - 1))]
    return (round(lo * 100.0, 2), round(hi * 100.0, 2))


def rdkit_symmetry_permutations(target_dir: Path, heavy: list[int], reference: dict[int, tuple[float, float, float]]) -> tuple[list[tuple[int, ...]], str]:
    """Compute chirality-aware heavy-atom automorphisms via RDKit from ligand.fdmol + crystal coords.

    Returns (list of index-permutations into `heavy`, method_label).
    Identity tuple(range(len(heavy))) is always present at index 0.
    """
    identity = tuple(range(len(heavy)))
    try:
        from rdkit import Chem
    except ImportError:
        return [identity], "unavailable_direct_only"

    serial_to_idx = {s: idx for idx, s in enumerate(heavy)}
    ref_rows = json.loads((target_dir / "crystal_ligand_heavy.json").read_text(encoding="utf-8"))
    elem_by_serial = {int(r["serial"]): r["element"].strip() for r in ref_rows}

    rw = Chem.RWMol()
    pt = Chem.GetPeriodicTable()
    for s in heavy:
        sym = elem_by_serial[s].capitalize()
        rw.AddAtom(Chem.Atom(pt.GetAtomicNumber(sym)))

    bond_map = {
        "single": Chem.BondType.SINGLE,
        "double": Chem.BondType.DOUBLE,
        "triple": Chem.BondType.TRIPLE,
        "aromatic": Chem.BondType.AROMATIC,
    }
    fdmol_lines = (target_dir / "ligand.fdmol").read_text(encoding="utf-8").splitlines()
    for line in fdmol_lines:
        parts = line.split()
        if not parts or parts[0] != "bond":
            continue
        a, b = int(parts[1]), int(parts[2])
        if a not in serial_to_idx or b not in serial_to_idx:
            continue
        ia, ib = serial_to_idx[a], serial_to_idx[b]
        if rw.GetBondBetweenAtoms(ia, ib) is not None:
            continue
        btype = bond_map.get(parts[3], Chem.BondType.SINGLE)
        rw.AddBond(ia, ib, btype)
        if "aromatic=true" in parts:
            rw.GetBondBetweenAtoms(ia, ib).SetIsAromatic(True)

    mol = rw.GetMol()
    conf = Chem.Conformer(len(heavy))
    for idx, s in enumerate(heavy):
        x, y, z = reference[s]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
        try:
            Chem.SetAromaticity(mol)
        except Exception:
            pass
    try:
        Chem.AssignStereochemistryFrom3D(mol)
    except Exception:
        pass

    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=4096)
    perms = {identity}
    for m in matches:
        if len(m) == len(heavy):
            perms.add(tuple(int(v) for v in m))
    ordered = [identity] + sorted(p for p in perms if p != identity)
    return ordered, "rdkit_chiral_substruct"


def evaluate_pdbqt_poses(
    pose_path: Path,
    template: dict,
    heavy: list[int],
    reference: dict[int, tuple[float, float, float]],
    sym_perms: list[tuple[int, ...]],
) -> dict:
    """Evaluate direct and symmetry-aware heavy-atom RMSD from a docked multi-model PDBQT."""
    poses = ce.parse_poses(pose_path)
    if len(poses) > 9:
        raise ValueError(f"more than 9 returned poses ({len(poses)})")

    ref_xyz = [reference[s] for s in heavy]
    expected_identities = [template[s][0] for s in heavy]
    expected_heavy_set = set(heavy)

    pose_rows: list[dict] = []
    for rank, (atoms, score) in enumerate(poses, 1):
        out_heavy_serials = [i for i, (ident, _) in sorted(atoms.items()) if ident[1] not in ("H", "HD")]
        if set(out_heavy_serials) == expected_heavy_set and all(atoms[s][0] == template[s][0] for s in heavy):
            pose_xyz = [atoms[s][1] for s in heavy]
        else:
            # Some external engines renumber serials; fall back to ordered identity check.
            out_heavy_idents = [atoms[i][0] for i in out_heavy_serials]
            if out_heavy_idents != expected_identities:
                raise ValueError("output heavy atom identities or order mismatch prepared ligand")
            pose_xyz = [atoms[i][1] for i in out_heavy_serials]

        direct = math.sqrt(sum(math.dist(r, p) ** 2 for r, p in zip(ref_xyz, pose_xyz)) / len(heavy))
        sym = min(
            math.sqrt(sum(math.dist(ref_xyz[i], pose_xyz[j]) ** 2 for i, j in enumerate(perm)) / len(heavy))
            for perm in sym_perms
        )
        if sym > direct + 1e-9:
            raise AssertionError(f"symmetry RMSD {sym} exceeded direct RMSD {direct}")
        pose_rows.append({
            "rank": rank,
            "score": score,
            "direct_rmsd": round(direct, 5),
            "sym_rmsd": round(min(sym, direct), 5),
        })

    return {
        "pose_count": len(pose_rows),
        "top1_direct_rmsd": pose_rows[0]["direct_rmsd"],
        "top9_direct_rmsd": min(r["direct_rmsd"] for r in pose_rows),
        "top1_sym_rmsd": pose_rows[0]["sym_rmsd"],
        "top9_sym_rmsd": min(r["sym_rmsd"] for r in pose_rows),
        "top1_score": pose_rows[0]["score"],
    }


def build_command(
    arm: str,
    bins: dict[str, str],
    paths: dict[str, Path],
    box: dict,
    out_dir: Path,
    seed: int,
) -> tuple[list[str], Path]:
    """Construct exact subprocess argv and expected output PDBQT path for an arm."""
    if arm in RESIDENT_SCHEDULES or arm in ("fd_cuda_rmc_auto", "fd_cuda_rcsa"):
        argv = [
            bins["ferrumdock"], "dock",
            "--backend", "cuda",
            "--scoring", "vina",
            "--optimizer", "opt00",
            "--receptor", str(paths["receptor_manifest"]),
            "--ligand", str(paths["ligand_manifest"]),
            "--box-json", str(paths["box"]),
            "--out-dir", str(out_dir),
            "--seed", str(seed),
            "--num-modes", "9",
        ]
        if arm == "fd_cuda_rmc_auto":
            argv.extend(["--resident-mc", "--search-strategy", "mc"])
        elif arm in RESIDENT_SCHEDULES:
            chains, steps = RESIDENT_SCHEDULES[arm]
            argv.extend(["--resident-mc", "--search-strategy", "mc", "--exhaustiveness", str(chains),
                         "--mc-steps", str(steps), "--local-evals", "128"])
        elif arm == "fd_cuda_rcsa":
            argv.extend(["--resident-csa", "--search-strategy", "csa", "--init-sampler", "halton"])
        return argv, out_dir / "poses.pdbqt"

    if arm in ("unidock_gpu_balance", "unidock_gpu_detail"):
        out_dir.mkdir(parents=True, exist_ok=True)
        argv = build_unidock_batch_command(
            arm + "_batch", bins, paths["receptor"], [paths["ligand"]], box, out_dir, seed,
        )
        return argv, out_dir / f"{paths['ligand'].stem}_out.pdbqt"

    if arm == "vina_cpu_exh8":
        out_dir.mkdir(parents=True, exist_ok=True)
        pose_path = out_dir / "poses.pdbqt"
        cfg = {
            "receptor": str(paths["receptor"]),
            "ligand": str(paths["ligand"]),
            "center": list(box["center"]),
            "size": list(box["size"]),
            "exhaustiveness": 8,
            "num_modes": 9,
            "seed": int(seed),
            "out": str(pose_path),
        }
        argv = [bins["vina_python"], "-I", "-c", _VINA_WORKER_CODE, json.dumps(cfg)]
        return argv, pose_path

    if arm == "gnina_cnnoff":
        out_dir.mkdir(parents=True, exist_ok=True)
        pose_path = out_dir / "poses.pdbqt"
        cx, cy, cz = box["center"]
        sx, sy, sz = box["size"]
        argv = [
            bins["gnina"],
            "--receptor", str(paths["receptor"]),
            "--ligand", str(paths["ligand"]),
            "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
            "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
            "--cnn_scoring", "none",
            "--no_gpu",
            "--cpu", "1",
            "--exhaustiveness", "8",
            "--num_modes", "9",
            "--seed", str(seed),
            "--out", str(pose_path),
        ]
        return argv, pose_path

    raise ValueError(f"unsupported arm: {arm}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_unidock_batches(
    target_ids: list[str],
    cases: dict[str, tuple],
    max_batch: int = DEFAULT_BATCH_MAX,
) -> list[list[str]]:
    """Group targets that share receptor bytes and box into bounded batches of distinct ligands.

    Raises ValueError when ligand identities cannot be kept distinct (unsafe target id,
    case-insensitive id collision, or identical ligands in one receptor/box group) so a batch can never
    attribute one output to the wrong task.
    """
    if max_batch < 1:
        raise ValueError("batch max size must be >= 1")
    seen_ids: dict[str, str] = {}
    for tid in target_ids:
        if not _SAFE_ID.fullmatch(tid):
            raise ValueError(f"target id {tid!r} is not safe as a batch ligand filename")
        if seen_ids.setdefault(tid.lower(), tid) != tid:
            raise ValueError(f"target ids {seen_ids[tid.lower()]!r} and {tid!r} collide case-insensitively")
    groups: dict[tuple, list[str]] = {}
    ligand_owner: dict[tuple, str] = {}
    for tid in target_ids:
        paths, box, *_ = cases[tid]
        key = (
            _sha256(paths["receptor"]),
            tuple(float(v) for v in box["center"]),
            tuple(float(v) for v in box["size"]),
        )
        identity = (key, _sha256(paths["ligand"]))
        if identity in ligand_owner:
            raise ValueError(f"targets {ligand_owner[identity]!r} and {tid!r} have identical ligand files in one group")
        ligand_owner[identity] = tid
        groups.setdefault(key, []).append(tid)
    batches: list[list[str]] = []
    for members in groups.values():
        for i in range(0, len(members), max_batch):
            batches.append(members[i:i + max_batch])
    return batches


def validate_batch_resume(batches, records, arms, seeds):
    """Never silently rerun part of a batch as a different search."""
    expected = {tid: group for group in batches for tid in group}
    seen = set()
    for row in records:
        arm, seed, tid = row["arm"], int(row["seed"]), row["target_id"]
        if arm not in arms or seed not in seeds or tid not in expected:
            continue
        if (arm, seed, tid) in seen or row.get("batch_targets") != expected[tid]:
            raise ValueError(f"duplicate or changed Uni-Dock batch for {arm}:{seed}:{tid}")
        seen.add((arm, seed, tid))
    for arm, seed, first in {(a, s, expected[t][0]) for a, s, t in seen}:
        if not all((arm, seed, tid) in seen for tid in expected[first]):
            raise ValueError(f"partial Uni-Dock batch for {arm}:{seed}:{first}; use a fresh output")


def build_unidock_batch_command(
    arm: str,
    bins: dict[str, str],
    receptor: Path,
    ligands: list[Path],
    box: dict,
    out_dir: Path,
    seed: int,
) -> list[str]:
    """Uni-Dock argv for one same-receptor, same-box, multi-ligand --gpu_batch call."""
    if arm not in UNIDOCK_BATCH_ARMS:
        raise ValueError(f"unsupported batch arm: {arm}")
    if not ligands:
        raise ValueError("empty ligand batch")
    mode = "balance" if arm == "unidock_gpu_balance_batch" else "detail"
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]
    return [
        bins["unidock"],
        "--receptor", str(receptor),
        "--gpu_batch", *[str(p) for p in ligands],
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--scoring", "vina",
        "--search_mode", mode,
        "--num_modes", "9",
        "--seed", str(seed),
        "--dir", str(out_dir),
    ]


def run_unidock_batch(
    arm: str,
    batch: list[str],
    all_targets: dict,
    seed: int,
    bins: dict[str, str],
    syms: dict[str, tuple[list[tuple[int, ...]], str]],
    cases: dict[str, tuple],
    timeout_s: int,
    batch_index: int,
) -> list[dict]:
    """Run one batch process; return one record per task with its own failure accounting.

    Process wall time is split evenly across tasks (so per-task sums equal batch wall);
    the unsplit value is kept in batch_wall_seconds.
    """
    n = len(batch)
    if not n or plan_unidock_batches(batch, cases, n) != [batch]:
        raise ValueError("expected a single nonempty compatible batch")
    batch_id = f"{arm}:{seed}:{batch_index}:{batch[0]}"
    rows: dict[str, dict] = {}
    for tid in batch:
        rows[tid] = {
            **_empty_result(arm, tid, all_targets[tid], seed, *syms[tid]),
            "batch_timeout_s": timeout_s * n,
            "batch_id": batch_id,
            "batch_size": n,
            "batch_targets": list(batch),
            "batch_wall_seconds": None,
            "batch_exit_code": None,
        }

    def fail_all(reason: str) -> list[dict]:
        for r in rows.values():
            r["failure_reason"] = reason
        return list(rows.values())

    paths0, box, *_ = cases[batch[0]]
    batch_timeout = timeout_s * n
    with tempfile.TemporaryDirectory(prefix=f"fd-ext-{arm}-batch{batch_index}-{seed}-") as tmp:
        stage = Path(tmp) / "ligands"
        out_dir = Path(tmp) / "out"
        stage.mkdir()
        out_dir.mkdir()
        staged: list[Path] = []
        for tid in batch:
            dst = stage / f"{tid}.pdbqt"
            shutil.copyfile(cases[tid][0]["ligand"], dst)
            staged.append(dst)
        argv = build_unidock_batch_command(arm, bins, paths0["receptor"], staged, box, out_dir, seed)
        t0 = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        exit_code: int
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
            r["wall_seconds"] = wall / n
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
            if name not in produced or not (out_dir / name).is_file() or (out_dir / name).is_symlink():
                row["failure_reason"] = f"missing_pose_output: {name}"
                continue
            _, _, template, heavy, reference = cases[tid]
            try:
                row.update(evaluate_pdbqt_poses(out_dir / name, template, heavy, reference, syms[tid][0]))
            except Exception as exc:
                row["failure_reason"] = f"pose_validation: {exc}"
                continue
            row["success"] = True
            if unexpected_note:
                row["batch_warning"] = unexpected_note
    return list(rows.values())


def read_search_seconds(manifest_file: Path, row: dict | None = None) -> float | None:
    """Read optional native counters and timing without affecting pose validation."""
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return None
        effort = manifest.get("effort")
        if row is not None and isinstance(effort, dict):
            for key in ("mc_proposals_requested", "mc_proposals_completed", "total_evaluations",
                        "total_local_solves", "converged_local_solves", "truncated_local_solves", "failed_local_solves"):
                value = effort.get(key)
                if type(value) is int and value >= 0:
                    row[key] = value
        timing = manifest.get("timing_ms")
        search_ms = timing.get("search_ms") if isinstance(timing, dict) else None
        if type(search_ms) not in (int, float):
            return None
        seconds = search_ms / 1000.0
    except (OSError, ValueError, OverflowError, RecursionError):
        return None
    return round(seconds, 5) if math.isfinite(seconds) and seconds >= 0 else None


def _empty_result(arm, target_id, target_meta, seed, sym_perms, sym_method) -> dict:
    return {
        "arm": arm,
        "target_id": target_id,
        "seed": seed,
        "split": target_meta.get("split", "unknown"),
        "origin": target_meta.get("origin", "unknown"),
        "torsion_stratum": target_meta["ligand"]["torsion_stratum"],
        "active_torsions": target_meta["ligand"]["active_torsions"],
        "pocket_type": target_meta["pocket"]["pocket_type"],
        "metal_adjacent": bool(target_meta["receptor"].get("metal_adjacent", False)),
        "formal_charge": int(target_meta["ligand"].get("formal_charge", 0)),
        "sym_method": sym_method,
        "sym_permutations": len(sym_perms),
        "success": False,
        "failure_reason": None,
        "wall_seconds": None,
        "search_seconds": None,
        "exit_code": None,
        "top1_direct_rmsd": None,
        "top9_direct_rmsd": None,
        "top1_sym_rmsd": None,
        "top9_sym_rmsd": None,
        "pose_count": 0,
    }


def run_one(
    arm: str,
    target_id: str,
    target_meta: dict,
    seed: int,
    target_dir: Path,
    bins: dict[str, str],
    sym_perms: list[tuple[int, ...]],
    sym_method: str,
    case: tuple,
    timeout_s: int,
) -> dict:
    """Execute one (arm, target_id, seed) attempt and return a flat result record."""
    paths, box, template, heavy, reference = case
    row = _empty_result(arm, target_id, target_meta, seed, sym_perms, sym_method)
    with tempfile.TemporaryDirectory(prefix=f"fd-ext-{arm}-{target_id}-{seed}-") as tmp:
        out_dir = Path(tmp) / "out"
        argv, pose_path = build_command(arm, bins, paths, box, out_dir, seed)
        t0 = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
            row["exit_code"] = res.returncode
            stderr_tail = (res.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            timed_out = True
            row["exit_code"] = -1
        finally:
            row["wall_seconds"] = round(time.perf_counter() - t0, 5)

        if arm.startswith("fd_"):
            row["search_seconds"] = read_search_seconds(out_dir / "manifest.json", row)
        if timed_out:
            row["failure_reason"] = f"timeout_{timeout_s}s"
            return row
        if row["exit_code"] != 0:
            row["failure_reason"] = f"exit_{row['exit_code']}: {stderr_tail.strip()[:160]}"
            return row

        if not pose_path.is_file():
            row["failure_reason"] = f"missing_pose_output: {pose_path.name}"
            return row

        try:
            measured = evaluate_pdbqt_poses(pose_path, template, heavy, reference, sym_perms)
        except Exception as exc:
            row["failure_reason"] = f"pose_validation: {exc}"
            return row

        row.update(measured)
        row["success"] = True
        return row


def summarize_subset(records: list[dict]) -> dict:
    """Compute hit rates, clustered CIs, latencies, and completion rates for a filtered record slice."""
    n_planned = len(records)
    completed = [r for r in records if r["success"]]
    n_ok = len(completed)
    n_fail = n_planned - n_ok
    walls = [float(r["wall_seconds"]) for r in records if isinstance(r.get("wall_seconds"), (int, float))]
    searches = [float(r["search_seconds"]) for r in completed if isinstance(r.get("search_seconds"), (int, float))]

    by_target: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_target[r["target_id"]].append(r)

    def metric_stats(field: str) -> dict:
        hits = sum(
            1 for r in completed
            if isinstance(r.get(field), (int, float)) and r[field] <= RMSD_THRESHOLD
        )
        t_rates = [
            (
                sum(
                    1 for rr in rows
                    if rr["success"] and isinstance(rr.get(field), (int, float)) and rr[field] <= RMSD_THRESHOLD
                ),
                len(rows),
            )
            for rows in by_target.values()
        ]
        ci = bootstrap_target_cluster_ci(t_rates)
        pct = round(100.0 * hits / n_planned, 2) if n_planned else None
        return {
            "hits": hits,
            "planned": n_planned,
            "pct": pct,
            "ci95_pct": list(ci) if ci else None,
        }

    total_wall = sum(walls)
    completions_per_wall_hour = round(n_ok * 3600.0 / total_wall, 1) if total_wall > 0 else None
    fail_reasons = dict(Counter(r["failure_reason"] for r in records if not r["success"] and r.get("failure_reason")))
    return {
        "n_targets": len(by_target),
        "n_planned": n_planned,
        "n_completed": n_ok,
        "n_failed": n_fail,
        "failure_reasons": fail_reasons,
        "top1_direct": metric_stats("top1_direct_rmsd"),
        "top9_direct": metric_stats("top9_direct_rmsd"),
        "top1_sym": metric_stats("top1_sym_rmsd"),
        "top9_sym": metric_stats("top9_sym_rmsd"),
        "wall_median_s": round(statistics.median(walls), 4) if walls else None,
        "wall_p90_s": round(percentile(walls, 0.90), 4) if walls else None,
        "search_median_s": round(statistics.median(searches), 4) if searches else None,
        "search_p90_s": round(percentile(searches, 0.90), 4) if searches else None,
        "throughput_completed_per_hour": completions_per_wall_hour,
    }


def aggregate_records(records: list[dict], arms_order: list[str]) -> dict:
    """Aggregate flat run records across arms, splits, torsion strata, pocket types, and chemistry flags."""
    summary: dict = {"overall": {}, "by_split": {}, "by_stratum": {}, "by_pocket": {}, "by_feature": {}}
    for arm in arms_order:
        arm_rows = [r for r in records if r["arm"] == arm]
        if not arm_rows:
            continue
        summary["overall"][arm] = summarize_subset(arm_rows)
        summary["by_split"][arm] = {
            sp: summarize_subset([r for r in arm_rows if r["split"] == sp])
            for sp in sorted({r["split"] for r in arm_rows})
        }
        summary["by_stratum"][arm] = {
            st: summarize_subset([r for r in arm_rows if r["torsion_stratum"] == st])
            for st in ("0-2", "3-6", "7-12", "13+")
            if any(r["torsion_stratum"] == st for r in arm_rows)
        }
        summary["by_pocket"][arm] = {
            pk: summarize_subset([r for r in arm_rows if r["pocket_type"] == pk])
            for pk in ("buried", "open", "interface")
            if any(r["pocket_type"] == pk for r in arm_rows)
        }
        summary["by_feature"][arm] = {
            "metal_adjacent": summarize_subset([r for r in arm_rows if r["metal_adjacent"]]),
            "non_metal": summarize_subset([r for r in arm_rows if not r["metal_adjacent"]]),
            "charged_ligand": summarize_subset([r for r in arm_rows if r["formal_charge"] != 0]),
            "neutral_ligand": summarize_subset([r for r in arm_rows if r["formal_charge"] == 0]),
        }
    return summary


def format_markdown(title: str, agg: dict, arms_order: list[str], metadata: dict) -> str:
    """Render concise Markdown summary tables for overall, split, and strata comparisons."""
    timeout_s = metadata.get("timeout_s")
    timeout_label = f"`{timeout_s}s`" if timeout_s is not None else "unavailable or mixed"
    lines = [
        f"# {title}",
        "",
        f"- **Manifest:** `{metadata.get('manifest_path', '')}` (`{metadata.get('n_targets', 0)}` targets)",
        f"- **Seeds:** `{metadata.get('seeds', [])}` | **Timeout:** {timeout_label}",
        f"- **Success criterion:** Heavy-atom receptor-frame RMSD `<= 2.0 Å` (Direct and RDKit chirality-aware Symmetry); failures remain in planned denominators.",
        "",
        COMPLETION_RATE_DEFINITION,
        "",
        "## Overall Summary",
        "",
        "| Arm | Targets | Completed / Planned | Top-1 Direct (`<=2Å`) [95% CI] | Top-9 Direct | Top-1 Sym (`<=2Å`) [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour |",
        "| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |",
    ]

    if any(a in UNIDOCK_BATCH_ARMS for a in arms_order):
        lines.insert(6, "For `_batch` arms E2E columns are amortized subprocess wall per task, not latency. "
                     "Batch timeout is the per-task limit times batch size; check `batch_size` for singleton runs.\n")

    def fmt_hit(st: dict, with_ci: bool = False) -> str:
        base = f"{st['hits']}/{st['planned']} ({st['pct']:.1f}%)" if st["pct"] is not None else "0/0"
        if with_ci and st["ci95_pct"]:
            return f"{base} [{st['ci95_pct'][0]:.1f}–{st['ci95_pct'][1]:.1f}%]"
        return base

    for arm in arms_order:
        s = agg["overall"].get(arm)
        if not s:
            continue
        lat = f"{s['wall_median_s']:.3f} / {s['wall_p90_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
        thr = f"{s['throughput_completed_per_hour']:.0f}" if s["throughput_completed_per_hour"] is not None else "n/a"
        lines.append(
            f"| `{arm}` | {s['n_targets']} | {s['n_completed']}/{s['n_planned']} | "
            f"{fmt_hit(s['top1_direct'], True)} | {fmt_hit(s['top9_direct'])} | "
            f"{fmt_hit(s['top1_sym'], True)} | {fmt_hit(s['top9_sym'])} | {lat} | {thr} |"
        )

    lines.extend(["", "## Split Breakdown (`dev` vs `held_out`)", "",
                  "| Arm | Split | Completed / Planned | Top-1 Direct | Top-9 Direct | Top-1 Sym | Top-9 Sym | E2E Med (s) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm in arms_order:
        for sp, s in agg["by_split"].get(arm, {}).items():
            lat = f"{s['wall_median_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
            lines.append(
                f"| `{arm}` | `{sp}` | {s['n_completed']}/{s['n_planned']} | "
                f"{fmt_hit(s['top1_direct'])} | {fmt_hit(s['top9_direct'])} | "
                f"{fmt_hit(s['top1_sym'])} | {fmt_hit(s['top9_sym'])} | {lat} |"
            )

    lines.extend(["", "## Torsion Stratum Breakdown (Top-1 Sym / Direct)", "",
                  "| Arm | Stratum | n_planned | Top-1 Direct (%) | Top-1 Sym (%) | Top-9 Sym (%) | E2E Med (s) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in arms_order:
        for st, s in agg["by_stratum"].get(arm, {}).items():
            lat = f"{s['wall_median_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
            lines.append(
                f"| `{arm}` | `{st}` | {s['n_planned']} | "
                f"{s['top1_direct']['pct'] or 0.0:.1f}% | {s['top1_sym']['pct'] or 0.0:.1f}% | "
                f"{s['top9_sym']['pct'] or 0.0:.1f}% | {lat} |"
            )

    return "\n".join(lines) + "\n"


@contextlib.contextmanager
def gpu_lock(lock_path: Path, enabled: bool):
    if not enabled:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--targets-dir", required=True, type=Path)
    parser.add_argument("--arms", required=True, help=f"Comma-separated subset of {','.join(ALL_ARMS)}")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--split", choices=("all", "dev", "held_out"), default="all")
    parser.add_argument("--targets", help="Optional comma-separated target ID subset")
    parser.add_argument(
        "--out-jsonl", required=True, type=Path,
        help="Per-attempt results. Archive this JSONL with the panel manifest and summaries.",
    )
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--summary-md", required=True, type=Path)
    parser.add_argument("--title", default="External Comparator Panel Results")
    parser.add_argument("--ferrumdock", type=Path)
    parser.add_argument("--unidock", type=Path)
    parser.add_argument("--vina-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gnina", type=Path)
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true", help="Read --out-jsonl and emit summaries without running docking")
    parser.add_argument("--no-gpu-lock", action="store_true")
    parser.add_argument(
        "--unidock-batch-max", type=int, default=DEFAULT_BATCH_MAX,
        help="Max ligands per Uni-Dock batch process for unidock_gpu_*_batch arms (opt-in arms; default %(default)s)",
    )
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            sys.exit(f"unsupported arm {a}; expected one of {ALL_ARMS}")
    seeds_all = args.seeds.strip().lower() == "all"
    seeds = [] if seeds_all else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.unidock_batch_max < 1:
        sys.exit("--unidock-batch-max must be >= 1")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_targets = manifest["targets"]
    if args.targets:
        wanted = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
        target_ids = [t for t in wanted if t in all_targets]
    else:
        target_ids = sorted(
            tid for tid, meta in all_targets.items()
            if args.split == "all" or meta.get("split") == args.split
        )

    bins: dict[str, str] = {"vina_python": str(args.vina_python)}
    if not args.aggregate_only:
        if any(a.startswith("fd_") for a in arms):
            if not args.ferrumdock or not args.ferrumdock.is_file():
                sys.exit("--ferrumdock is required for fd_* arms")
            bins["ferrumdock"] = str(args.ferrumdock.resolve())
        if any(a.startswith("unidock_") for a in arms):
            if not args.unidock or not args.unidock.is_file():
                sys.exit("--unidock is required for unidock_* arms")
            bins["unidock"] = str(args.unidock.resolve())
        if "gnina_cnnoff" in arms:
            if not args.gnina or not args.gnina.is_file():
                sys.exit("--gnina is required for gnina_cnnoff arm")
            bins["gnina"] = str(args.gnina.resolve())

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing_records: list[dict] = []
    done_keys: set[tuple[str, str, int]] = set()
    if (args.resume or args.aggregate_only) and args.out_jsonl.is_file():
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            existing_records.append(rec)
            done_keys.add((rec["arm"], rec["target_id"], int(rec["seed"])))

    new_records: list[dict] = []
    if not args.aggregate_only:
        gpu_selected = [a for a in arms if a in GPU_ARMS]
        batch_selected = [a for a in arms if a in UNIDOCK_BATCH_ARMS]
        cpu_selected = [a for a in arms if a in CPU_ARMS]
        cpu_workers = max(1, args.cpu_workers)
        protocol = {"timeout_s": args.timeout}
        if gpu_selected or batch_selected:
            protocol["gpu_lock_enabled"] = not args.no_gpu_lock
        if cpu_selected:
            protocol["cpu_workers"] = cpu_workers
        # Preload target geometry and RDKit symmetry permutations once per target.
        cases: dict[str, tuple] = {}
        syms: dict[str, tuple[list[tuple[int, ...]], str]] = {}
        for tid in target_ids:
            tdir = args.targets_dir.resolve() / tid
            case = ce.load_case(tdir)
            cases[tid] = case
            syms[tid] = rdkit_symmetry_permutations(tdir, case[3], case[4])

        batches: list[list[str]] = []
        if batch_selected:
            try:
                batches = plan_unidock_batches(target_ids, cases, args.unidock_batch_max)
                validate_batch_resume(batches, existing_records, batch_selected, seeds)
            except ValueError as exc:
                sys.exit(f"unsafe Uni-Dock batch plan: {exc}")
            if not any(len(b) > 1 for b in batches):
                print("warning: only singleton Uni-Dock batches; not a multi-ligand throughput measurement", file=sys.stderr)
            protocol["unidock_batch_max"] = args.unidock_batch_max

        mode = "a" if args.resume else "w"
        with args.out_jsonl.open(mode, encoding="utf-8") as log_f:
            if gpu_selected:
                with gpu_lock(DEFAULT_GPU_LOCK, not args.no_gpu_lock):
                    for seed in seeds:
                        # Rotate GPU arm execution order by seed to balance warm cache effects.
                        shift = seed % len(gpu_selected)
                        rotated = gpu_selected[shift:] + gpu_selected[:shift]
                        for arm in rotated:
                            for tid in target_ids:
                                if (arm, tid, seed) in done_keys:
                                    continue
                                rec = run_one(
                                    arm, tid, all_targets[tid], seed,
                                    args.targets_dir.resolve() / tid, bins,
                                    syms[tid][0], syms[tid][1], cases[tid], args.timeout,
                                )
                                rec["protocol"] = protocol
                                log_f.write(json.dumps(rec) + "\n")
                                log_f.flush()
                                new_records.append(rec)
                                done_keys.add((arm, tid, seed))

            if batch_selected:
                with gpu_lock(DEFAULT_GPU_LOCK, not args.no_gpu_lock):
                    for seed in seeds:
                        for arm in batch_selected:
                            for bi, full in enumerate(batches):
                                if (arm, full[0], seed) in done_keys:
                                    continue
                                for rec in run_unidock_batch(
                                    arm, full, all_targets, seed, bins, syms, cases, args.timeout, bi,
                                ):
                                    rec["protocol"] = protocol
                                    log_f.write(json.dumps(rec) + "\n")
                                    log_f.flush()
                                    new_records.append(rec)
                                    done_keys.add((arm, rec["target_id"], seed))

            if cpu_selected:
                jobs = [
                    (arm, tid, seed)
                    for seed in seeds
                    for arm in cpu_selected
                    for tid in target_ids
                    if (arm, tid, seed) not in done_keys
                ]
                with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
                    futs = {
                        pool.submit(
                            run_one, arm, tid, all_targets[tid], seed,
                            args.targets_dir.resolve() / tid, bins,
                            syms[tid][0], syms[tid][1], cases[tid], args.timeout,
                        ): (arm, tid, seed)
                        for arm, tid, seed in jobs
                    }
                    for fut in as_completed(futs):
                        rec = fut.result()
                        rec["protocol"] = protocol
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        new_records.append(rec)

    all_records = existing_records + new_records
    # Filter to requested target_ids / arms / seeds so summary matches requested slice.
    target_set = set(target_ids)
    arm_set = set(arms)
    seed_set = set(seeds)
    scoped = [
        r for r in all_records
        if r["target_id"] in target_set and r["arm"] in arm_set and (seeds_all or int(r["seed"]) in seed_set)
    ]
    used_seeds = sorted({int(r["seed"]) for r in scoped}) if seeds_all else seeds
    agg = aggregate_records(scoped, arms)
    meta = {
        "manifest_path": str(args.manifest),
        "n_targets": len(target_ids),
        "split": args.split,
        "arms": arms,
        "seeds": used_seeds,
        "total_records": len(scoped),
        "throughput_completed_per_hour_definition": COMPLETION_RATE_DEFINITION,
    }
    # Resume and aggregate-only can combine rows from different or unknown protocols.
    for key, relevant_arms, value_type in (
        ("timeout_s", ALL_ARMS, int),
        ("unidock_batch_max", UNIDOCK_BATCH_ARMS, int),
        ("cpu_workers", CPU_ARMS, int),
        ("gpu_lock_enabled", GPU_ARMS + UNIDOCK_BATCH_ARMS, bool),
    ):
        values = set()
        for row in scoped:
            if row["arm"] not in relevant_arms:
                continue
            protocol = row.get("protocol")
            value = protocol.get(key) if isinstance(protocol, dict) else None
            if type(value) is not value_type:
                break
            values.add(value)
        else:
            if len(values) == 1:
                meta[key] = values.pop()
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps({"metadata": meta, "summary": agg}, indent=2) + "\n", encoding="utf-8")
    args.summary_md.parent.mkdir(parents=True, exist_ok=True)
    args.summary_md.write_text(format_markdown(args.title, agg, arms, meta), encoding="utf-8")
    print(f"Wrote {len(scoped)} records -> {args.summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
