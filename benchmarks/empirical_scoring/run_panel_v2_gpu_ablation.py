#!/usr/bin/env python3
"""Panel v2 GPU Frozen-Pool Validation & Ablation Harness (`pack` + `analyze`).

Two subcommands:
  1. `pack`:
     Packages `benchmarks/panel_v2/manifest.json` (121 targets: 82 `dev` + 39
     `held_out`; default 5 seeds `[42, 43, 44, 45, 46]` -> 605 tasks) into a
     self-contained, strictly pre-label-sealed transfer bundle + tarball ready
     for GPU execution (`ferrumdock screen`), along with:
       - `screen_manifest.json` (605 tasks grouped by target for grid reuse)
       - `smoke_manifest.json` (4 tasks covering metal_24, rot13plus_24,
         held_out, and dev)
       - optional `bin/ferrumdock`
     Verifies every input file SHA-256 against the panel manifest and strictly
     excludes `crystal_ligand_heavy.json` from the staged bundle and tarball.

  2. `analyze`:
     Two-phase pre-label-sealed frozen-pool ablation evaluator reading per-task
     `empirical_pool.json` emitted by `--dump-empirical-pool`:
       - Phase 1 seals every `empirical_pool.json` SHA-256 into
         `sealed_pool_receipt.json` BEFORE opening `crystal_ligand_heavy.json`.
       - Phase 2 computes direct and chiral/symmetry-aware heavy-atom RMSD vs
         `crystal_ligand_heavy.json`, applies canonical 2.0 A greedy
         re-clustering down to `num_modes=9`, evaluates all 8 pre-registered
         arms (`A0_core_v1_coarse` .. `A7_R4b_vinardo`) plus the automatic
         Safety+Mechanism-promoted combination (`A8_promoted_combined`), and
         reports Safety Gates + Mechanism Gates (`R1`, `R2`, `R3`, `R4a`,
         `R4b`, and optional `R5` via `--r5-runs-dir`) across all 5 strata
         (`pooled_121`, `dev_82`, `held_out_39`, `metal_24`, `rot13plus_24`)
         with 10,000-draw paired target-cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PANEL_MANIFEST = REPO / "benchmarks/panel_v2/manifest.json"
DEFAULT_TARGETS_ROOT = REPO / "data/local/panel_v2/targets"
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

SCREEN_MANIFEST_SCHEMA = "fd-screen-manifest-v1"
PACK_ALLOWED_FILES = (
    "receptor.fdmol",
    "receptor.pdbqt",
    "ligand.fdmol",
    "ligand.pdbqt",
    "box.json",
)
FORBIDDEN_BUNDLE_SUBSTRINGS = ("crystal", "ref_sdf", "reference_sdf")

RMSD_HIT_THRESHOLD = 2.0
CANONICAL_CLUSTER_RMSD = 2.0
COARSE_POOL_CAP = 20
FINE_POOL_CAP = 50
NUM_MODES = 9

CLASH_RHO_THRESHOLD = 0.75
POLISH_SHIFT_LIMIT = 0.6

# Pre-registered unfitted physical weights matching `EmpiricalScoringProfile::core_v2()`
# in `crates/fd-scoring/src/empirical/profile.rs` and coordinator protocol #113/#115/#124.
PB_WALL_WEIGHT = 1.0
METAL_COORD_WEIGHT = 1.5
HBOND_RESID_WEIGHT = 0.5
TORSION_HINGE_WEIGHT = 0.10
SUPPORT_LOG_WEIGHT = 0.20
VINARDO_MIX_WEIGHT = 0.25

PRE_REGISTERED_ARMS: tuple[str, ...] = (
    "A0_core_v1_coarse",
    "A1_R1_fine_pool50",
    "A2_R2_wall",
    "A3_R3_metal",
    "A4_R4a_hb_resid",
    "A5_R4a_tors_hinge",
    "A6_R4b_support",
    "A7_R4b_vinardo",
)
ADDITIVE_ARMS: tuple[str, ...] = (
    "A2_R2_wall",
    "A3_R3_metal",
    "A4_R4a_hb_resid",
    "A5_R4a_tors_hinge",
    "A6_R4b_support",
    "A7_R4b_vinardo",
)
PROMOTED_ARM = "A8_promoted_combined"

SAFETY_CI_LOWER_LIMIT_PP = -1.0
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261224

METAL_AD_TYPES = frozenset(
    {"Zn", "Mg", "Mn", "Fe", "Ca", "Cu", "Co", "Ni", "Cd", "Hg", "Mo"}
)
METAL_COORD_DIST_LO = 1.8
METAL_COORD_DIST_HI = 2.8

STRATA_NAMES: tuple[str, ...] = (
    "pooled_121",
    "dev_82",
    "held_out_39",
    "metal_24",
    "rot13plus_24",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_seeds(spec: str) -> list[int]:
    seeds = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not seeds:
        raise ValueError("seeds list must be non-empty")
    return seeds


def is_metal_target(meta: dict) -> bool:
    rec = meta.get("receptor") or {}
    return bool(rec.get("retained_ions"))


def is_rot13plus_target(meta: dict) -> bool:
    lig = meta.get("ligand") or {}
    if lig.get("torsion_stratum") == "13+":
        return True
    active = lig.get("active_torsions")
    return active is not None and int(active) >= 13


def load_panel_manifest(manifest_path: Path) -> dict[str, dict]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    targets = raw.get("targets")
    if isinstance(targets, dict):
        return {str(k): dict(v) for k, v in sorted(targets.items())}
    if isinstance(targets, list):
        out = {}
        for row in targets:
            tid = str(row["target_id"])
            out[tid] = dict(row)
        return dict(sorted(out.items()))
    raise ValueError(f"Unsupported panel manifest format in {manifest_path}")


# ---------------- Pack Subcommand ----------------


def select_smoke_targets(targets_meta: dict[str, dict], count: int = 4) -> list[str]:
    """Deterministically select up to `count` smoke targets covering metal, rot13+, held_out, dev."""
    ordered = sorted(targets_meta.keys())
    selected: list[str] = []

    def pick_first(pred) -> None:
        for tid in ordered:
            if tid not in selected and pred(tid, targets_meta[tid]):
                selected.append(tid)
                return

    # 1. Metal target
    pick_first(lambda _tid, m: is_metal_target(m))
    # 2. High-torsion (rot 13+) target
    pick_first(lambda _tid, m: is_rot13plus_target(m))
    # 3. Held-out target
    pick_first(lambda _tid, m: m.get("split") == "held_out")
    # 4. Ordinary dev target (prefer non-metal, non-13+)
    pick_first(
        lambda _tid, m: m.get("split") == "dev"
        and not is_metal_target(m)
        and not is_rot13plus_target(m)
    )
    # Fill any remaining slots deterministically
    for tid in ordered:
        if len(selected) >= count:
            break
        if tid not in selected:
            selected.append(tid)
    return selected[:count]


def _build_screen_manifest_payload(target_ids: list[str], seeds: list[int]) -> dict:
    tasks = []
    for tid in target_ids:
        for seed in seeds:
            tasks.append(
                {
                    "task_id": f"{tid}__s{seed}",
                    "receptor": f"targets/{tid}/receptor.fdmol",
                    "ligand": f"targets/{tid}/ligand.fdmol",
                    "box_json": f"targets/{tid}/box.json",
                    "seed": int(seed),
                }
            )
    return {
        "schema_version": SCREEN_MANIFEST_SCHEMA,
        "tasks": tasks,
    }


def _assert_no_forbidden_bundle_paths(paths: list[str]) -> None:
    bad = []
    for rel in paths:
        low = rel.lower()
        if any(tok in low for tok in FORBIDDEN_BUNDLE_SUBSTRINGS):
            bad.append(rel)
    if bad:
        raise ValueError(f"Pre-label sealing violation: forbidden files in GPU bundle: {bad[:5]}")


def pack_panel_v2_bundle(
    panel_manifest: Path,
    targets_root: Path,
    out_dir: Path,
    tarball_path: Path | None,
    seeds: list[int],
    binary_path: Path | None = None,
    remote_dir: str = "~/ferrumdock_panel_v2_gpu",
    subset_ids: set[str] | None = None,
) -> dict:
    """Pack a strictly pre-label-sealed Panel v2 GPU screen bundle and tarball."""
    targets_meta = load_panel_manifest(panel_manifest)
    if subset_ids is not None:
        missing = subset_ids - set(targets_meta.keys())
        if missing:
            raise ValueError(f"Unknown subset target IDs: {sorted(missing)}")
        targets_meta = {k: targets_meta[k] for k in sorted(subset_ids)}

    target_ids = sorted(targets_meta.keys())
    if not target_ids:
        raise ValueError("No targets selected to pack")

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / "bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    verified_file_count = 0
    for tid in target_ids:
        meta = targets_meta[tid]
        src_tdir = targets_root / tid
        dst_tdir = bundle_dir / "targets" / tid
        dst_tdir.mkdir(parents=True, exist_ok=True)
        files_meta = meta.get("files") or {}

        for fname in PACK_ALLOWED_FILES:
            src_f = src_tdir / fname
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing required input for {tid}: {src_f}")
            actual_sha = sha256_file(src_f)
            expected_entry = files_meta.get(fname)
            if expected_entry and expected_entry.get("sha256"):
                expected_sha = str(expected_entry["sha256"])
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {tid}/{fname}: got {actual_sha}, expected {expected_sha}"
                    )
            shutil.copy2(src_f, dst_tdir / fname)
            verified_file_count += 1

    screen_payload = _build_screen_manifest_payload(target_ids, seeds)
    screen_manifest_path = bundle_dir / "screen_manifest.json"
    screen_manifest_path.write_text(json.dumps(screen_payload, indent=2) + "\n", encoding="utf-8")

    smoke_tids = select_smoke_targets(targets_meta, count=min(4, len(target_ids)))
    smoke_payload = _build_screen_manifest_payload(smoke_tids, [seeds[0]])
    smoke_manifest_path = bundle_dir / "smoke_manifest.json"
    smoke_manifest_path.write_text(json.dumps(smoke_payload, indent=2) + "\n", encoding="utf-8")

    bundled_binary_sha: str | None = None
    if binary_path is not None:
        if not binary_path.is_file():
            raise FileNotFoundError(f"Requested binary not found: {binary_path}")
        dst_bin = bundle_dir / "bin" / "ferrumdock"
        dst_bin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(binary_path, dst_bin)
        dst_bin.chmod(0o755)
        bundled_binary_sha = sha256_file(dst_bin)

    # Strictly audit every staged file BEFORE archiving.
    staged_rel_paths = sorted(
        p.relative_to(bundle_dir).as_posix() for p in bundle_dir.rglob("*") if p.is_file()
    )
    _assert_no_forbidden_bundle_paths(staged_rel_paths)

    tarball_sha: str | None = None
    tarball_bytes: int | None = None
    if tarball_path is not None:
        tarball_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = "ferrumdock_panel_v2_gpu"
        with tarfile.open(tarball_path, "w:gz") as tf:
            for rel in staged_rel_paths:
                tf.add(bundle_dir / rel, arcname=f"{prefix}/{rel}")
        # Verify tarball contents also contain zero crystal/reference files.
        with tarfile.open(tarball_path, "r:gz") as tf:
            members = [m.name for m in tf.getmembers() if m.isfile()]
        _assert_no_forbidden_bundle_paths(members)
        tarball_sha = sha256_file(tarball_path)
        tarball_bytes = tarball_path.stat().st_size

    bin_cmd = f"{remote_dir}/bin/ferrumdock" if binary_path is not None else "./bin/ferrumdock"
    commands = {
        "smoke": (
            f"cd {remote_dir} && {bin_cmd} screen --manifest smoke_manifest.json "
            f"--backend cuda --policy-preset resident-wide@1 --scoring vina "
            f"--exhaustiveness 1024 --mc-steps 30 --local-evals 128 --num-modes 9 "
            f"--pose-ranking empirical-core-v1 --pose-ranking-pre-rmsd 1.25 "
            f"--pose-ranking-pool 50 --pb-clash-polish --dump-empirical-pool "
            f"--devices 0,1 --out-dir results/smoke_wide --progress"
        ),
        "resident_wide_pool50": (
            f"cd {remote_dir} && {bin_cmd} screen --manifest screen_manifest.json "
            f"--backend cuda --policy-preset resident-wide@1 --scoring vina "
            f"--exhaustiveness 1024 --mc-steps 30 --local-evals 128 --num-modes 9 "
            f"--pose-ranking empirical-core-v1 --pose-ranking-pre-rmsd 1.25 "
            f"--pose-ranking-pool 50 --pb-clash-polish --dump-empirical-pool "
            f"--devices 0,1 --out-dir results/panel_v2_wide_pool50 --progress"
        ),
        "resident_dof_v2_r5": (
            f"cd {remote_dir} && {bin_cmd} screen --manifest screen_manifest.json "
            f"--backend cuda --policy-preset resident-dof-v2 --scoring vina "
            f"--exhaustiveness 1024 --num-modes 9 "
            f"--pose-ranking empirical-core-v1 --pose-ranking-pre-rmsd 1.25 "
            f"--pose-ranking-pool 50 --pb-clash-polish --dump-empirical-pool "
            f"--devices 0,1 --out-dir results/panel_v2_dof_v2_pool50 --progress"
        ),
    }

    receipt = {
        "schema_version": "panel-v2-gpu-bundle-v1",
        "panel_manifest": str(panel_manifest),
        "panel_manifest_sha256": sha256_file(panel_manifest),
        "num_targets": len(target_ids),
        "splits": {
            "dev": sum(1 for tid in target_ids if targets_meta[tid].get("split") == "dev"),
            "held_out": sum(1 for tid in target_ids if targets_meta[tid].get("split") == "held_out"),
            "metal_24": sum(1 for tid in target_ids if is_metal_target(targets_meta[tid])),
            "rot13plus_24": sum(1 for tid in target_ids if is_rot13plus_target(targets_meta[tid])),
        },
        "seeds": seeds,
        "num_screen_tasks": len(screen_payload["tasks"]),
        "screen_manifest_sha256": sha256_file(screen_manifest_path),
        "smoke_targets": [
            {
                "target_id": tid,
                "split": targets_meta[tid].get("split"),
                "metal": is_metal_target(targets_meta[tid]),
                "rot13plus": is_rot13plus_target(targets_meta[tid]),
            }
            for tid in smoke_tids
        ],
        "num_smoke_tasks": len(smoke_payload["tasks"]),
        "smoke_manifest_sha256": sha256_file(smoke_manifest_path),
        "verified_input_files": verified_file_count,
        "staged_file_count": len(staged_rel_paths),
        "pre_label_sealed_no_crystal": True,
        "bundled_binary_sha256": bundled_binary_sha,
        "tarball_path": str(tarball_path) if tarball_path is not None else None,
        "tarball_sha256": tarball_sha,
        "tarball_bytes": tarball_bytes,
        "commands": commands,
    }
    (out_dir / "bundle_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


# ---------------- Geometry, Symmetry RMSD & Receptor Metal Parsing ----------------


def rmsd_direct(
    a: list[tuple[float, float, float]],
    b: list[tuple[float, float, float]],
) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f"RMSD coordinate length mismatch: {len(a)} vs {len(b)}")
    s = 0.0
    for (x, y, z), (u, v, w) in zip(a, b, strict=True):
        dx = x - u
        dy = y - v
        dz = z - w
        s += dx * dx + dy * dy + dz * dz
    return math.sqrt(s / len(a))


def rmsd_permuted(
    pred: list[tuple[float, float, float]],
    ref: list[tuple[float, float, float]],
    perm: tuple[int, ...],
) -> float:
    s = 0.0
    for i, j in enumerate(perm):
        px, py, pz = pred[i]
        rx, ry, rz = ref[j]
        dx = px - rx
        dy = py - ry
        dz = pz - rz
        s += dx * dx + dy * dy + dz * dz
    return math.sqrt(s / len(perm))


def symmetry_rmsd(
    pred: list[tuple[float, float, float]],
    ref: list[tuple[float, float, float]],
    perms: list[tuple[int, ...]],
) -> tuple[float, float]:
    """Return `(direct_rmsd, symmetry_rmsd)` in angstroms."""
    direct = rmsd_direct(pred, ref)
    best = direct
    for perm in perms:
        r = rmsd_permuted(pred, ref, perm)
        if r < best:
            best = r
    return direct, best


def load_heavy_crystal(
    crystal_path: Path,
) -> tuple[list[int], list[tuple[float, float, float]], list[str], list[str]]:
    raw = json.loads(crystal_path.read_text(encoding="utf-8"))
    serials: list[int] = []
    coords: list[tuple[float, float, float]] = []
    elements: list[str] = []
    names: list[str] = []
    for entry in raw:
        serials.append(int(entry["serial"]))
        c = entry["coords"]
        coords.append((float(c[0]), float(c[1]), float(c[2])))
        elements.append(str(entry.get("element", "")))
        names.append(str(entry.get("atom_name", "")))
    return serials, coords, elements, names


def _parse_pdbqt_atoms(pdbqt_path: Path) -> list[tuple[int, str, tuple[float, float, float]]]:
    atoms: list[tuple[int, str, tuple[float, float, float]]] = []
    for line in pdbqt_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            serial = int(line[6:11])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            ad_type = line[77:].strip() if len(line) >= 78 else line.split()[-1]
            atoms.append((serial, ad_type, (x, y, z)))
    return atoms


def _signed_tet_volume(
    center: tuple[float, float, float],
    n0: tuple[float, float, float],
    n1: tuple[float, float, float],
    n2: tuple[float, float, float],
    n3: tuple[float, float, float],
) -> float:
    ax, ay, az = n0[0] - center[0], n0[1] - center[1], n0[2] - center[2]
    bx, by, bz = n1[0] - center[0], n1[1] - center[1], n1[2] - center[2]
    cx, cy, cz = n2[0] - center[0], n2[1] - center[1], n2[2] - center[2]
    dx, dy, dz = n3[0] - center[0], n3[1] - center[1], n3[2] - center[2]
    u1, u2, u3 = bx - ax, by - ay, bz - az
    v1, v2, v3 = cx - ax, cy - ay, cz - az
    w1, w2, w3 = dx - ax, dy - ay, dz - az
    return (
        u1 * (v2 * w3 - v3 * w2)
        - u2 * (v1 * w3 - v3 * w1)
        + u3 * (v1 * w2 - v2 * w1)
    )


def _signed_3nbr_volume(
    center: tuple[float, float, float],
    n0: tuple[float, float, float],
    n1: tuple[float, float, float],
    n2: tuple[float, float, float],
) -> float:
    ax, ay, az = n0[0] - center[0], n0[1] - center[1], n0[2] - center[2]
    bx, by, bz = n1[0] - center[0], n1[1] - center[1], n1[2] - center[2]
    cx, cy, cz = n2[0] - center[0], n2[1] - center[1], n2[2] - center[2]
    return (
        ax * (by * cz - bz * cy)
        - ay * (bx * cz - bz * cx)
        + az * (bx * cy - by * cx)
    )


def _try_rdkit_chiral_automorphisms(
    atoms: list[tuple[int, str, tuple[float, float, float]]],
    bonds: list[tuple[int, int, str, bool]],
    heavy_serials: list[int],
    max_matches: int,
) -> list[tuple[int, ...]] | None:
    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
    except Exception:
        return None

    ad_to_elem = {
        "A": "C",
        "C": "C",
        "N": "N",
        "NA": "N",
        "NS": "N",
        "O": "O",
        "OA": "O",
        "OS": "O",
        "S": "S",
        "SA": "S",
        "H": "H",
        "HD": "H",
        "HS": "H",
        "P": "P",
        "F": "F",
        "Cl": "Cl",
        "CL": "Cl",
        "Br": "Br",
        "BR": "Br",
        "I": "I",
        "B": "B",
        "Si": "Si",
        "Se": "Se",
    }
    bt_map = {
        "single": Chem.BondType.SINGLE,
        "double": Chem.BondType.DOUBLE,
        "triple": Chem.BondType.TRIPLE,
        "aromatic": Chem.BondType.AROMATIC,
    }
    rw = Chem.RWMol()
    serial_to_idx: dict[int, int] = {}
    for serial, ad_type, _xyz in atoms:
        el = ad_to_elem.get(ad_type, ad_type)
        atom = Chem.Atom(el)
        atom.SetIntProp("_fd_serial", serial)
        serial_to_idx[serial] = rw.AddAtom(atom)
    for a, b, order, is_arom in bonds:
        if a in serial_to_idx and b in serial_to_idx:
            ia, ib = serial_to_idx[a], serial_to_idx[b]
            if rw.GetBondBetweenAtoms(ia, ib) is None:
                bt = bt_map.get(order, Chem.BondType.SINGLE)
                rw.AddBond(ia, ib, bt)
                if is_arom:
                    rw.GetBondBetweenAtoms(ia, ib).SetIsAromatic(True)
                    rw.GetAtomWithIdx(ia).SetIsAromatic(True)
                    rw.GetAtomWithIdx(ib).SetIsAromatic(True)
    conf = Chem.Conformer(len(atoms))
    for serial, _ad, (x, y, z) in atoms:
        conf.SetAtomPosition(serial_to_idx[serial], Point3D(x, y, z))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        )
        Chem.AssignStereochemistryFrom3D(mol)
        mol_no_h = Chem.RemoveHs(mol, sanitize=False)
        Chem.AssignStereochemistryFrom3D(mol_no_h)
    except Exception:
        return None

    # Map heavy-atom indices in `mol_no_h` to our canonical `heavy_serials` order
    serial_to_heavy_pos = {s: idx for idx, s in enumerate(heavy_serials)}
    mol_order = [mol_no_h.GetAtomWithIdx(i).GetIntProp("_fd_serial") for i in range(mol_no_h.GetNumAtoms())]
    if len(mol_order) != len(heavy_serials) or set(mol_order) != set(heavy_serials):
        return None
    mol_idx_to_hpos = [serial_to_heavy_pos[s] for s in mol_order]
    hpos_to_mol_idx = [0] * len(heavy_serials)
    for midx, hpos in enumerate(mol_idx_to_hpos):
        hpos_to_mol_idx[hpos] = midx

    raw_matches = list(
        mol_no_h.GetSubstructMatches(
            mol_no_h, uniquify=False, useChirality=True, maxMatches=max_matches
        )
    )
    if not raw_matches:
        return None
    perms: list[tuple[int, ...]] = []
    for match in raw_matches:
        perm = tuple(mol_idx_to_hpos[match[hpos_to_mol_idx[i]]] for i in range(len(heavy_serials)))
        perms.append(perm)
    return perms


def compute_heavy_automorphisms(
    fdmol_path: Path,
    pdbqt_path: Path,
    crystal_serials: list[int],
    crystal_coords: list[tuple[float, float, float]] | None = None,
    use_rdkit: bool = True,
    max_matches: int = 4096,
) -> tuple[list[tuple[int, ...]], str]:
    """Compute exact chiral/symmetry-preserving heavy-atom automorphisms from `fdmol` + `pdbqt`.

    Reuses the exact WL-color-refinement + backtracking algorithm from
    `benchmarks/audit_search_policy_rmsd.py` as a zero-dependency pure-Python
    baseline (with 3D tetrahedral chirality filtering on distinct-neighbor
    stereocenters), and uses RDKit `useChirality=True` when available.
    """
    atoms = _parse_pdbqt_atoms(pdbqt_path)
    ad = {s: ad_t for s, ad_t, _ in atoms}
    heavy_atoms = [(s, ad_t, xyz) for s, ad_t, xyz in atoms if ad_t not in ("H", "HD", "HS")]
    hs = [s for s, _, _ in heavy_atoms]
    if hs != crystal_serials:
        raise ValueError(
            f"Heavy-atom serial order mismatch between {pdbqt_path.name} ({len(hs)}) "
            f"and crystal_ligand_heavy.json ({len(crystal_serials)})"
        )
    hi = {s: i for i, s in enumerate(hs)}
    heavy_xyz = crystal_coords if crystal_coords is not None else [xyz for _, _, xyz in heavy_atoms]

    bonds: list[tuple[int, int, str, bool]] = []
    full: dict[int, list[int]] = {s: [] for s, _, _ in atoms}
    adj: list[dict[int, int]] = [{} for _ in hs]
    aromatic = [False] * len(hs)
    hydrogens = [0] * len(hs)
    order_code = {"single": 1, "double": 2, "triple": 3, "aromatic": 4}

    for line in fdmol_path.read_text(encoding="utf-8").splitlines():
        toks = line.split()
        if not toks or toks[0] != "bond":
            continue
        a, b = int(toks[1]), int(toks[2])
        order = toks[3]
        is_arom = "aromatic=true" in toks
        bonds.append((a, b, order, is_arom))
        tag = 2 * order_code.get(order, 1) + int(is_arom)
        if a in full and b in full:
            full[a].append(b)
            full[b].append(a)
        if a in hi and b in hi:
            i, j = hi[a], hi[b]
            adj[i][j] = tag
            adj[j][i] = tag
            aromatic[i] |= is_arom
            aromatic[j] |= is_arom
        elif a in hi:
            hydrogens[hi[a]] += 1
        elif b in hi:
            hydrogens[hi[b]] += 1

    if use_rdkit:
        rdkit_perms = _try_rdkit_chiral_automorphisms(atoms, bonds, hs, max_matches=max_matches)
        if rdkit_perms:
            return rdkit_perms, "rdkit-chiral-graph"

    labels = []
    for i, s in enumerate(hs):
        a = ad[s]
        nb = [ad[t] for t in full.get(s, ())]
        hetero = any(t not in ("C", "A", "H", "HD") for t in nb)
        hd = "HD" in nb
        el = {"A": "C", "NA": "N", "OA": "O", "SA": "S"}.get(a, a)
        if a in ("C", "A"):
            xs = "CP" if hetero else "CH"
        elif a in ("N", "NA", "O", "OA"):
            xs = {"N": ("NP", "ND"), "NA": ("NA", "NDA"), "O": ("OP", "OD"), "OA": ("OA", "ODA")}[a][int(hd)]
        else:
            xs = a
        labels.append((el, aromatic[i], hydrogens[i], xs))

    def encode(seq: list) -> list[int]:
        table: dict = {}
        return [table.setdefault(x, len(table)) for x in seq]

    colors = encode(labels)
    while True:
        new_colors = encode(
            [(colors[i], tuple(sorted((b, colors[j]) for j, b in adj[i].items()))) for i in range(len(hs))]
        )
        if new_colors == colors:
            break
        colors = new_colors

    choices = [[j for j in range(len(hs)) if colors[j] == colors[i]] for i in range(len(hs))]
    raw_perms: list[tuple[int, ...]] = []
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def visit() -> None:
        if len(raw_perms) >= max_matches:
            return
        if len(mapping) == len(hs):
            raw_perms.append(tuple(mapping[i] for i in range(len(hs))))
            return
        best_opt = None
        for i in range(len(hs)):
            if i in mapping:
                continue
            poss = [
                j
                for j in choices[i]
                if j not in used and all(adj[i].get(a) == adj[j].get(b) for a, b in mapping.items())
            ]
            if not poss:
                return
            opt = (len(poss), -sum(k in mapping for k in adj[i]), i, poss)
            if best_opt is None or opt < best_opt:
                best_opt = opt
        assert best_opt is not None
        _, _, i, poss = best_opt
        for j in poss:
            mapping[i] = j
            used.add(j)
            visit()
            used.remove(j)
            del mapping[i]

    visit()

    # Pure-Python 3D chirality filter for tetrahedral centers with distinct neighbor colors
    chiral_centers: list[tuple[int, tuple[int, ...], float]] = []
    for i in range(len(hs)):
        nbrs = sorted(adj[i].keys())
        if len(nbrs) == 4 and len({colors[n] for n in nbrs}) == 4:
            vol = _signed_tet_volume(
                heavy_xyz[i],
                heavy_xyz[nbrs[0]],
                heavy_xyz[nbrs[1]],
                heavy_xyz[nbrs[2]],
                heavy_xyz[nbrs[3]],
            )
            if abs(vol) > 0.25:
                chiral_centers.append((i, tuple(nbrs), vol))
        elif len(nbrs) == 3 and not aromatic[i] and len({colors[n] for n in nbrs}) == 3:
            vol = _signed_3nbr_volume(
                heavy_xyz[i],
                heavy_xyz[nbrs[0]],
                heavy_xyz[nbrs[1]],
                heavy_xyz[nbrs[2]],
            )
            if abs(vol) > 0.20:
                chiral_centers.append((i, tuple(nbrs), vol))

    if chiral_centers:
        filtered: list[tuple[int, ...]] = []
        for perm in raw_perms:
            ok = True
            for i, nbrs, vol in chiral_centers:
                j = perm[i]
                mapped = [perm[n] for n in nbrs]
                if len(nbrs) == 4:
                    mvol = _signed_tet_volume(
                        heavy_xyz[j],
                        heavy_xyz[mapped[0]],
                        heavy_xyz[mapped[1]],
                        heavy_xyz[mapped[2]],
                        heavy_xyz[mapped[3]],
                    )
                else:
                    mvol = _signed_3nbr_volume(
                        heavy_xyz[j],
                        heavy_xyz[mapped[0]],
                        heavy_xyz[mapped[1]],
                        heavy_xyz[mapped[2]],
                    )
                if vol * mvol <= 0.0:
                    ok = False
                    break
            if ok:
                filtered.append(perm)
        if filtered:
            raw_perms = filtered

    if not raw_perms:
        raw_perms = [tuple(range(len(hs)))]
    return raw_perms, "fdmol-graph-pure-python"


def load_receptor_metal_coords(receptor_pdbqt: Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Extract receptor metal ion `(ad_type, (x, y, z))` coordinates from `receptor.pdbqt`."""
    metals: list[tuple[str, tuple[float, float, float]]] = []
    if not receptor_pdbqt.is_file():
        return metals
    for line in receptor_pdbqt.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            ad_type = line[77:].strip() if len(line) >= 78 else line.split()[-1]
            if ad_type in METAL_AD_TYPES:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                metals.append((ad_type, (x, y, z)))
    return metals


def min_metal_distance(
    heavy_coords: list[tuple[float, float, float]],
    metals: list[tuple[str, tuple[float, float, float]]],
) -> float | None:
    if not heavy_coords or not metals:
        return None
    best_d2 = float("inf")
    for x, y, z in heavy_coords:
        for _ad, (mx, my, mz) in metals:
            dx = x - mx
            dy = y - my
            dz = z - mz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
    return math.sqrt(best_d2) if math.isfinite(best_d2) else None


# ---------------- Frozen Pool Loading, Scoring & Canonical Re-Clustering ----------------


def normalize_pool_candidates(raw_obj: object) -> list[dict]:
    """Normalize an `empirical_pool.json` payload into a deterministic candidate list."""
    if isinstance(raw_obj, list):
        items = raw_obj
    elif isinstance(raw_obj, dict):
        items = raw_obj.get("candidates")
        if items is None:
            items = raw_obj.get("pool")
        if items is None:
            items = raw_obj.get("entries")
        if items is None:
            raise ValueError("empirical_pool.json dict missing 'candidates'/'pool'/'entries' list")
    else:
        raise ValueError(f"Unsupported empirical_pool.json top-level type: {type(raw_obj).__name__}")

    out: list[dict] = []
    for idx, raw in enumerate(items):
        vina_inter = float(raw.get("vina_inter", 0.0))
        vina_intra = float(raw.get("vina_intra", 0.0))
        vinardo_inter = float(raw.get("vinardo_inter", 0.0))
        vinardo_intra = float(raw.get("vinardo_intra", 0.0))
        vina_sum = float(raw["vina_sum"]) if raw.get("vina_sum") is not None else (vina_inter + vina_intra)
        vinardo_sum = (
            float(raw["vinardo_sum"]) if raw.get("vinardo_sum") is not None else (vinardo_inter + vinardo_intra)
        )
        raw_rho = raw.get("rho_min")
        rho_min = float("inf") if raw_rho is None else float(raw_rho)
        raw_pre_rho = raw.get("pre_polish_rho_min")
        pre_rho = None if raw_pre_rho is None else float(raw_pre_rho)
        coords = [
            (float(pt[0]), float(pt[1]), float(pt[2]))
            for pt in raw["heavy_coords"]
        ]
        out.append(
            {
                "pool_index": int(raw.get("pool_index", idx)),
                "vina_inter": vina_inter,
                "vina_intra": vina_intra,
                "vinardo_inter": vinardo_inter,
                "vinardo_intra": vinardo_intra,
                "vina_sum": vina_sum,
                "vinardo_sum": vinardo_sum,
                "core_v1_score": float(raw["core_v1_score"]),
                "ionic_attract": float(raw.get("ionic_attract", 0.0)),
                "halo_bond": float(raw.get("halo_bond", 0.0)),
                "pi_stack": float(raw.get("pi_stack", 0.0)),
                "metal_coord": float(raw.get("metal_coord", 0.0)),
                "hbond_geom_resid": float(raw.get("hbond_geom_resid", 0.0)),
                "torsion_strain": float(raw.get("torsion_strain", 0.0)),
                "torsion_strain_hinge": float(raw.get("torsion_strain_hinge", 0.0)),
                "pb_wall_76": float(raw.get("pb_wall_76", 0.0)),
                "rho_min": rho_min,
                "pre_polish_rho_min": pre_rho,
                "polished": bool(raw.get("polished", False)),
                "polish_rmsd_shift": float(raw.get("polish_rmsd_shift", 0.0)),
                "polish_delta_vina": float(raw.get("polish_delta_vina", 0.0)),
                "n_unique_chains": int(raw.get("n_unique_chains", 1)),
                "heavy_coords": coords,
            }
        )
    return out


def greedy_cluster_candidates(
    candidates: list[dict],
    rmsd_cutoff: float = CANONICAL_CLUSTER_RMSD,
    max_modes: int = NUM_MODES,
) -> list[dict]:
    """Canonical greedy heavy-atom RMSD clustering preserving input rank order."""
    selected: list[dict] = []
    for cand in candidates:
        coords = cand["heavy_coords"]
        if all(rmsd_direct(coords, kept["heavy_coords"]) >= rmsd_cutoff for kept in selected):
            selected.append(cand)
            if len(selected) >= max_modes:
                break
    return selected


def arm_delta(
    arm: str,
    cand: dict,
    metal_weight: float = METAL_COORD_WEIGHT,
) -> float:
    """Additive energy delta (lower is better) layered onto `A1_R1_fine_pool50` (`core_v1_score`)."""
    if arm == "A2_R2_wall":
        return PB_WALL_WEIGHT * float(cand["pb_wall_76"])
    if arm == "A3_R3_metal":
        return metal_weight * float(cand["metal_coord"])
    if arm == "A4_R4a_hb_resid":
        return HBOND_RESID_WEIGHT * float(cand["hbond_geom_resid"])
    if arm == "A5_R4a_tors_hinge":
        return TORSION_HINGE_WEIGHT * float(cand["torsion_strain_hinge"])
    if arm == "A6_R4b_support":
        return -SUPPORT_LOG_WEIGHT * math.log(1.0 + max(0, int(cand["n_unique_chains"])))
    if arm == "A7_R4b_vinardo":
        return VINARDO_MIX_WEIGHT * (float(cand["vinardo_sum"]) - float(cand["vina_sum"]))
    raise ValueError(f"Unsupported additive arm: {arm}")


def score_candidate_for_arm(
    arm: str,
    cand: dict,
    promoted_arms: tuple[str, ...] = (),
    metal_weight: float = METAL_COORD_WEIGHT,
) -> float:
    base = float(cand["core_v1_score"])
    if arm in ("A0_core_v1_coarse", "A1_R1_fine_pool50"):
        return base
    if arm == PROMOTED_ARM:
        return base + sum(arm_delta(a, cand, metal_weight=metal_weight) for a in promoted_arms)
    return base + arm_delta(arm, cand, metal_weight=metal_weight)


def select_modes_for_arm(
    arm: str,
    candidates: list[dict],
    promoted_arms: tuple[str, ...] = (),
    num_modes: int = NUM_MODES,
    metal_weight: float = METAL_COORD_WEIGHT,
) -> tuple[list[dict], list[dict]]:
    """Return `(pool_used, selected_modes)` for one pre-registered or promoted arm."""
    if not candidates:
        return [], []
    if arm == "A0_core_v1_coarse":
        by_vina = sorted(candidates, key=lambda c: (c["vina_sum"], c["pool_index"]))
        coarse_pool = greedy_cluster_candidates(
            by_vina, rmsd_cutoff=CANONICAL_CLUSTER_RMSD, max_modes=COARSE_POOL_CAP
        )
        reranked = sorted(coarse_pool, key=lambda c: (c["core_v1_score"], c["pool_index"]))
        return coarse_pool, reranked[:num_modes]

    fine_pool = candidates[:FINE_POOL_CAP]
    ranked = sorted(
        fine_pool,
        key=lambda c: (
            score_candidate_for_arm(arm, c, promoted_arms=promoted_arms, metal_weight=metal_weight),
            c["pool_index"],
        ),
    )
    selected = greedy_cluster_candidates(
        ranked, rmsd_cutoff=CANONICAL_CLUSTER_RMSD, max_modes=num_modes
    )
    return fine_pool, selected


# ---------------- Statistics, Safety Gate & Mechanism Gates ----------------


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]],
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    if not per_target_deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [
        100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k
        for _ in range(n_draws)
    ]
    draws.sort()
    return [
        round(draws[int(0.025 * (n_draws - 1))], 2),
        round(draws[int(0.975 * (n_draws - 1))], 2),
    ]


def paired_delta(
    arm_rows: list[dict],
    base_rows: list[dict],
    metric_fn,
    n_draws: int = BOOTSTRAP_DRAWS,
    boot_seed: int = BOOTSTRAP_SEED,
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
        "n": n,
        "gains": gains,
        "losses": losses,
        "delta_pp": round(100.0 * (gains - losses) / n, 2) if n else 0.0,
        "ci95_pp": bootstrap_ci_pp(deltas, n_draws=n_draws, seed=boot_seed),
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 4)


def _stratum_filter(stratum: str):
    if stratum == "pooled_121":
        return lambda _r: True
    if stratum == "dev_82":
        return lambda r: r["split"] == "dev"
    if stratum == "held_out_39":
        return lambda r: r["split"] == "held_out"
    if stratum == "metal_24":
        return lambda r: bool(r["metal_target"])
    if stratum == "rot13plus_24":
        return lambda r: bool(r["rot13plus_target"])
    raise ValueError(f"Unknown stratum: {stratum}")


def summarize_stratum(
    rows: list[dict],
    arm_names: list[str],
    stratum: str,
    n_draws: int = BOOTSTRAP_DRAWS,
    boot_seed: int = BOOTSTRAP_SEED,
) -> dict:
    pred = _stratum_filter(stratum)
    sub = [r for r in rows if pred(r)]
    by_arm = {a: [r for r in sub if r["arm"] == a] for a in arm_names}
    base_a0 = by_arm.get("A0_core_v1_coarse", by_arm[arm_names[0]])
    base_a1 = by_arm.get("A1_R1_fine_pool50", base_a0)

    arm_stats = []
    for arm in arm_names:
        rs = by_arm[arm]
        n = len(rs)
        fails = sum(1 for r in rs if r["status"] != "ok")
        t1_sym = sum(1 for r in rs if r["sym_first_hit"] == 1)
        t3_sym = sum(1 for r in rs if 1 <= r["sym_first_hit"] <= 3)
        t9_sym = sum(1 for r in rs if 1 <= r["sym_first_hit"] <= 9)
        pool_oracle = sum(1 for r in rs if r["pool_oracle_hit"])
        mrr_sym = (
            sum((1.0 / r["sym_first_hit"]) if r["sym_first_hit"] > 0 else 0.0 for r in rs) / n
            if n
            else 0.0
        )
        t1_dir = sum(1 for r in rs if r["direct_first_hit"] == 1)
        clash_top1 = sum(1 for r in rs if r["top1_clash_lt_75"])
        clash_rate_pct = round(100.0 * clash_top1 / n, 2) if n else 0.0

        vs_a0 = paired_delta(rs, base_a0, lambda r: r["sym_first_hit"] == 1, n_draws=n_draws, boot_seed=boot_seed)
        vs_a1 = paired_delta(rs, base_a1, lambda r: r["sym_first_hit"] == 1, n_draws=n_draws, boot_seed=boot_seed)
        vs_a0_pool = paired_delta(rs, base_a0, lambda r: bool(r["pool_oracle_hit"]), n_draws=n_draws, boot_seed=boot_seed)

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
                "pool_oracle": pool_oracle,
                "pool_oracle_pct": round(100.0 * pool_oracle / n, 2) if n else 0.0,
                "mrr_sym": round(mrr_sym, 4),
                "top1_direct": t1_dir,
                "top1_direct_pct": round(100.0 * t1_dir / n, 2) if n else 0.0,
                "top1_clash_lt_75": clash_top1,
                "top1_clash_lt_75_pct": clash_rate_pct,
                "vs_A0_top1_sym": vs_a0,
                "vs_A1_top1_sym": vs_a1,
                "vs_A0_pool_oracle": vs_a0_pool,
            }
        )

    return {
        "stratum": stratum,
        "num_targets": len({r["target_id"] for r in sub}),
        "arms": arm_stats,
    }


def evaluate_safety_gate(
    arm_stat: dict,
    base_stat: dict,
    vs_base: dict,
    ci_lower_limit_pp: float = SAFETY_CI_LOWER_LIMIT_PP,
) -> dict:
    """Safety Gate: pooled_121 lower 95% CI >= -1.0 pp, G >= L, and rho_min < 0.75 non-increasing."""
    ci_ok = vs_base["ci95_pp"][0] >= ci_lower_limit_pp
    gl_ok = vs_base["gains"] >= vs_base["losses"]
    clash_ok = arm_stat["top1_clash_lt_75_pct"] <= base_stat["top1_clash_lt_75_pct"] + 1e-12
    return {
        "passed": bool(ci_ok and gl_ok and clash_ok),
        "ci_lower_ok": bool(ci_ok),
        "gains_ge_losses_ok": bool(gl_ok),
        "clash_non_increasing_ok": bool(clash_ok),
        "vs_baseline": vs_base,
        "arm_clash_pct": arm_stat["top1_clash_lt_75_pct"],
        "base_clash_pct": base_stat["top1_clash_lt_75_pct"],
    }


def evaluate_mechanism_gates(
    rows: list[dict],
    strata_by_name: dict[str, dict],
    polish_diag: dict,
    unpolished_clash_top1: dict | None = None,
) -> dict[str, dict]:
    """Compute Mechanism Gates for R1, R2, R3, R4a, R4b (without peeking at held_out_39)."""
    pooled = {a["arm"]: a for a in strata_by_name["pooled_121"]["arms"]}
    dev = {a["arm"]: a for a in strata_by_name["dev_82"]["arms"]}
    metal = {a["arm"]: a for a in strata_by_name["metal_24"]["arms"]}

    by_arm = {a: {(r["target_id"], r["seed"]): r for r in rows if r["arm"] == a} for a in pooled}

    # --- R1: Fine pre-clustering pool (1.25 A, pool=50) vs coarse (2.0 A, pool=20) ---
    a0_map = by_arm["A0_core_v1_coarse"]
    a1_map = by_arm["A1_R1_fine_pool50"]
    common_keys = sorted(set(a0_map) & set(a1_map))
    sibling_pool_rescues = 0
    sibling_top1_rescues = 0
    for k in common_keys:
        r0, r1 = a0_map[k], a1_map[k]
        if (not r0["pool_oracle_hit"]) and r1["pool_oracle_hit"]:
            sibling_pool_rescues += 1
        if (not r0["pool_oracle_hit"]) and (r1["sym_first_hit"] == 1):
            sibling_top1_rescues += 1
    r1_pool_vs = pooled["A1_R1_fine_pool50"]["vs_A0_pool_oracle"]
    r1_gate = {
        "arm": "A1_R1_fine_pool50",
        "passed": bool(r1_pool_vs["gains"] >= r1_pool_vs["losses"] and (r1_pool_vs["gains"] > r1_pool_vs["losses"] or sibling_pool_rescues > 0)),
        "a0_pool_oracle_pct": pooled["A0_core_v1_coarse"]["pool_oracle_pct"],
        "a1_pool_oracle_pct": pooled["A1_R1_fine_pool50"]["pool_oracle_pct"],
        "vs_A0_pool_oracle": r1_pool_vs,
        "sibling_pool_rescues": sibling_pool_rescues,
        "sibling_top1_rescues": sibling_top1_rescues,
    }

    # --- R2: PB Pauli hard-wall + clash polish ---
    a1_clashes = pooled["A1_R1_fine_pool50"]["top1_clash_lt_75"]
    a2_clashes = pooled["A2_R2_wall"]["top1_clash_lt_75"]
    wall_eliminated = a1_clashes - a2_clashes
    pre_pool_clashes = polish_diag.get("pre_polish_clash_candidates")
    post_pool_clashes = polish_diag.get("post_polish_clash_candidates")
    polish_eliminated = (
        (pre_pool_clashes - post_pool_clashes)
        if (pre_pool_clashes is not None and post_pool_clashes is not None)
        else None
    )
    max_shift = polish_diag.get("polish_rmsd_shift_max")
    shift_ok = max_shift is None or max_shift <= POLISH_SHIFT_LIMIT + 1e-6
    r2_passed = bool(
        shift_ok
        and (
            wall_eliminated > 0
            or (polish_eliminated is not None and polish_eliminated > 0 and a2_clashes <= a1_clashes)
            or (
                unpolished_clash_top1 is not None
                and a2_clashes < unpolished_clash_top1["top1_clash_lt_75"]
            )
        )
    )
    r2_gate = {
        "arm": "A2_R2_wall",
        "passed": r2_passed,
        "a1_top1_clash_lt_75": a1_clashes,
        "a2_top1_clash_lt_75": a2_clashes,
        "wall_top1_clashes_eliminated": wall_eliminated,
        "shift_within_0_6A": shift_ok,
        "polish_diagnostics": polish_diag,
        "unpolished_baseline": unpolished_clash_top1,
    }

    # --- R3: Saturated first-shell metal coordination ---
    a3_map = by_arm["A3_R3_metal"]
    non_metal_diffs = 0
    metal_a1_active = 0
    metal_a3_active = 0
    metal_a1_mags: list[float] = []
    metal_a3_mags: list[float] = []
    metal_a1_dists: list[float] = []
    metal_a3_dists: list[float] = []
    metal_a1_in_window = 0
    metal_a3_in_window = 0
    metal_n = 0
    for k in common_keys:
        r1, r3 = a1_map[k], a3_map[k]
        if not r1["metal_target"]:
            if r1["top1_pool_index"] != r3["top1_pool_index"] or abs(r3["top1_metal_coord"]) > 1e-12:
                non_metal_diffs += 1
        else:
            metal_n += 1
            if r1["top1_metal_coord"] < -0.05:
                metal_a1_active += 1
            if r3["top1_metal_coord"] < -0.05:
                metal_a3_active += 1
            metal_a1_mags.append(abs(r1["top1_metal_coord"]))
            metal_a3_mags.append(abs(r3["top1_metal_coord"]))
            if r1["top1_min_metal_dist"] is not None:
                metal_a1_dists.append(r1["top1_min_metal_dist"])
                if METAL_COORD_DIST_LO <= r1["top1_min_metal_dist"] <= METAL_COORD_DIST_HI:
                    metal_a1_in_window += 1
            if r3["top1_min_metal_dist"] is not None:
                metal_a3_dists.append(r3["top1_min_metal_dist"])
                if METAL_COORD_DIST_LO <= r3["top1_min_metal_dist"] <= METAL_COORD_DIST_HI:
                    metal_a3_in_window += 1

    metal_vs = metal["A3_R3_metal"]["vs_A1_top1_sym"] if "A3_R3_metal" in metal else {"gains": 0, "losses": 0, "delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    coord_improved = (metal_a3_active > metal_a1_active) or (metal_a3_in_window > metal_a1_in_window)
    r3_passed = bool(
        non_metal_diffs == 0
        and metal_vs["gains"] >= metal_vs["losses"]
        and (metal_vs["gains"] > metal_vs["losses"] or coord_improved)
    )
    r3_gate = {
        "arm": "A3_R3_metal",
        "passed": r3_passed,
        "non_metal_diffs": non_metal_diffs,
        "metal_trials": metal_n,
        "metal_vs_A1_top1_sym": metal_vs,
        "a1_active_coord_rate_pct": round(100.0 * metal_a1_active / metal_n, 2) if metal_n else 0.0,
        "a3_active_coord_rate_pct": round(100.0 * metal_a3_active / metal_n, 2) if metal_n else 0.0,
        "a1_mean_abs_metal_coord": round(statistics.mean(metal_a1_mags), 4) if metal_a1_mags else 0.0,
        "a3_mean_abs_metal_coord": round(statistics.mean(metal_a3_mags), 4) if metal_a3_mags else 0.0,
        "a1_median_min_metal_dist": round(statistics.median(metal_a1_dists), 3) if metal_a1_dists else None,
        "a3_median_min_metal_dist": round(statistics.median(metal_a3_dists), 3) if metal_a3_dists else None,
        "a1_in_coord_window_pct": round(100.0 * metal_a1_in_window / len(metal_a1_dists), 2) if metal_a1_dists else None,
        "a3_in_coord_window_pct": round(100.0 * metal_a3_in_window / len(metal_a3_dists), 2) if metal_a3_dists else None,
    }

    # --- R4a & R4b: strictly use dev_82 + pooled_121 (never peek at held_out_39 for promotion) ---
    gates: dict[str, dict] = {
        "A1_R1_fine_pool50": r1_gate,
        "A2_R2_wall": r2_gate,
        "A3_R3_metal": r3_gate,
    }
    for arm in ("A4_R4a_hb_resid", "A5_R4a_tors_hinge", "A6_R4b_support", "A7_R4b_vinardo"):
        dev_vs = dev[arm]["vs_A1_top1_sym"] if arm in dev else {"gains": 0, "losses": 0, "delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}
        pool_vs = pooled[arm]["vs_A1_top1_sym"]
        passed = bool(dev_vs["gains"] > dev_vs["losses"] and pool_vs["gains"] > pool_vs["losses"])
        gates[arm] = {
            "arm": arm,
            "passed": passed,
            "dev_82_vs_A1_top1_sym": dev_vs,
            "pooled_121_vs_A1_top1_sym": pool_vs,
        }
    return gates


# ---------------- Phase 1 Sealing & Phase 2 Evaluation ----------------


def _seal_run_dir(
    runs_dir: Path,
    target_ids: list[str],
    seeds: list[int],
    label: str,
) -> tuple[dict, list[dict]]:
    """Phase 1: Seal every `empirical_pool.json` SHA-256 BEFORE opening crystal coordinates."""
    batch_man_path = runs_dir / "batch_manifest.json"
    batch_man_sha = sha256_file(batch_man_path) if batch_man_path.is_file() else None
    batch_man = json.loads(batch_man_path.read_text(encoding="utf-8")) if batch_man_path.is_file() else {}

    records: list[dict] = []
    missing_count = 0
    for tid in target_ids:
        for seed in seeds:
            task_id = f"{tid}__s{seed}"
            pool_path = runs_dir / "tasks" / task_id / "empirical_pool.json"
            if pool_path.is_file():
                pool_sha = sha256_file(pool_path)
                status = "ok"
            else:
                pool_sha = None
                status = "missing_pool"
                missing_count += 1
            records.append(
                {
                    "run_label": label,
                    "task_id": task_id,
                    "target_id": tid,
                    "seed": seed,
                    "status": status,
                    "pool_path": str(pool_path),
                    "pool_sha256": pool_sha,
                }
            )
    meta = {
        "label": label,
        "runs_dir": str(runs_dir),
        "batch_manifest_sha256": batch_man_sha,
        "configuration": batch_man.get("configuration", {}),
        "accounting": batch_man.get("accounting", {}),
        "total_tasks": len(records),
        "missing_pools": missing_count,
    }
    return meta, records


def _eval_task_for_arm(
    arm: str,
    tid: str,
    seed: int,
    meta: dict,
    candidates: list[dict] | None,
    ref_coords: list[tuple[float, float, float]],
    perms: list[tuple[int, ...]],
    metals: list[tuple[str, tuple[float, float, float]]],
    promoted_arms: tuple[str, ...] = (),
    metal_weight: float = METAL_COORD_WEIGHT,
) -> dict:
    base_row = {
        "target_id": tid,
        "seed": seed,
        "arm": arm,
        "split": str(meta.get("split", "unknown")),
        "metal_target": is_metal_target(meta),
        "rot13plus_target": is_rot13plus_target(meta),
    }
    if not candidates:
        return {
            **base_row,
            "status": "failed",
            "pool_size": 0,
            "modes_selected": 0,
            "sym_first_hit": 0,
            "direct_first_hit": 0,
            "pool_oracle_hit": False,
            "top1_sym_rmsd": None,
            "top1_direct_rmsd": None,
            "best_mode_sym_rmsd": None,
            "best_pool_sym_rmsd": None,
            "top1_rho_min": None,
            "top1_clash_lt_75": False,
            "top1_metal_coord": 0.0,
            "top1_min_metal_dist": None,
            "top1_pool_index": None,
        }

    pool_used, modes = select_modes_for_arm(
        arm,
        candidates,
        promoted_arms=promoted_arms,
        num_modes=NUM_MODES,
        metal_weight=metal_weight,
    )

    best_pool_sym = float("inf")
    for cand in pool_used:
        _, s_r = symmetry_rmsd(cand["heavy_coords"], ref_coords, perms)
        if s_r < best_pool_sym:
            best_pool_sym = s_r

    sym_hit = 0
    dir_hit = 0
    top1_sym = None
    top1_dir = None
    best_mode_sym = float("inf")
    for rk, cand in enumerate(modes, 1):
        d_r, s_r = symmetry_rmsd(cand["heavy_coords"], ref_coords, perms)
        if rk == 1:
            top1_dir = round(d_r, 4)
            top1_sym = round(s_r, 4)
        if s_r < best_mode_sym:
            best_mode_sym = s_r
        if dir_hit == 0 and d_r <= RMSD_HIT_THRESHOLD:
            dir_hit = rk
        if sym_hit == 0 and s_r <= RMSD_HIT_THRESHOLD:
            sym_hit = rk

    top1 = modes[0] if modes else None
    top1_rho = top1["rho_min"] if top1 is not None else float("inf")
    top1_metal_dist = (
        min_metal_distance(top1["heavy_coords"], metals)
        if (top1 is not None and metals)
        else None
    )

    return {
        **base_row,
        "status": "ok" if modes else "failed",
        "pool_size": len(pool_used),
        "modes_selected": len(modes),
        "sym_first_hit": sym_hit,
        "direct_first_hit": dir_hit,
        "pool_oracle_hit": bool(best_pool_sym <= RMSD_HIT_THRESHOLD),
        "top1_sym_rmsd": top1_sym,
        "top1_direct_rmsd": top1_dir,
        "best_mode_sym_rmsd": round(best_mode_sym, 4) if math.isfinite(best_mode_sym) else None,
        "best_pool_sym_rmsd": round(best_pool_sym, 4) if math.isfinite(best_pool_sym) else None,
        "top1_rho_min": round(top1_rho, 4) if math.isfinite(top1_rho) else None,
        "top1_clash_lt_75": bool(top1 is not None and top1_rho < CLASH_RHO_THRESHOLD),
        "top1_metal_coord": round(float(top1["metal_coord"]), 4) if top1 is not None else 0.0,
        "top1_min_metal_dist": round(top1_metal_dist, 4) if top1_metal_dist is not None else None,
        "top1_pool_index": int(top1["pool_index"]) if top1 is not None else None,
    }


def _collect_polish_diagnostics(pools_by_task: dict[tuple[str, int], list[dict]]) -> dict:
    total_cands = 0
    polished_count = 0
    shifts: list[float] = []
    delta_vinas: list[float] = []
    pre_clashes = 0
    post_clashes = 0
    has_pre_rho = False
    for cands in pools_by_task.values():
        for c in cands[:FINE_POOL_CAP]:
            total_cands += 1
            if c["rho_min"] < CLASH_RHO_THRESHOLD:
                post_clashes += 1
            if c["pre_polish_rho_min"] is not None:
                has_pre_rho = True
                if c["pre_polish_rho_min"] < CLASH_RHO_THRESHOLD:
                    pre_clashes += 1
            if c["polished"]:
                polished_count += 1
                shifts.append(c["polish_rmsd_shift"])
                delta_vinas.append(c["polish_delta_vina"])

    le_limit = sum(1 for x in shifts if x <= POLISH_SHIFT_LIMIT + 1e-6)
    return {
        "total_pool_candidates": total_cands,
        "polished_count": polished_count,
        "polished_pct": round(100.0 * polished_count / total_cands, 2) if total_cands else 0.0,
        "polish_rmsd_shift_median": round(statistics.median(shifts), 4) if shifts else None,
        "polish_rmsd_shift_p90": _percentile(shifts, 0.90),
        "polish_rmsd_shift_max": round(max(shifts), 4) if shifts else None,
        "polish_rmsd_shift_le_0_6A_pct": round(100.0 * le_limit / len(shifts), 2) if shifts else None,
        "polish_delta_vina_median": round(statistics.median(delta_vinas), 4) if delta_vinas else None,
        "polish_delta_vina_p90": _percentile(delta_vinas, 0.90),
        "polish_delta_vina_max": round(max(delta_vinas), 4) if delta_vinas else None,
        "pre_polish_clash_candidates": pre_clashes if has_pre_rho else None,
        "post_polish_clash_candidates": post_clashes,
    }


def _evaluate_r5_comparison(
    wide_rows_a1: list[dict],
    r5_pools_by_task: dict[tuple[str, int], list[dict]],
    targets_meta: dict[str, dict],
    seeds: list[int],
    ref_cache: dict[str, tuple[list[tuple[float, float, float]], list[tuple[int, ...]], list[tuple[str, tuple[float, float, float]]]]],
    n_draws: int,
    boot_seed: int,
    metal_weight: float,
) -> dict:
    r5_rows: list[dict] = []
    for tid in sorted(targets_meta.keys()):
        ref_coords, perms, metals = ref_cache[tid]
        meta = targets_meta[tid]
        for seed in seeds:
            cands = r5_pools_by_task.get((tid, seed))
            r5_rows.append(
                _eval_task_for_arm(
                    "A1_R1_fine_pool50",
                    tid,
                    seed,
                    meta,
                    cands,
                    ref_coords,
                    perms,
                    metals,
                    metal_weight=metal_weight,
                )
            )

    def _subset_cmp(label: str, pred) -> dict:
        w = [r for r in wide_rows_a1 if pred(r)]
        d = [r for r in r5_rows if pred(r)]
        n = len(d)
        w_o9 = sum(1 for r in w if 1 <= r["sym_first_hit"] <= 9)
        d_o9 = sum(1 for r in d if 1 <= r["sym_first_hit"] <= 9)
        w_t1 = sum(1 for r in w if r["sym_first_hit"] == 1)
        d_t1 = sum(1 for r in d if r["sym_first_hit"] == 1)
        w_pool = sum(1 for r in w if r["pool_oracle_hit"])
        d_pool = sum(1 for r in d if r["pool_oracle_hit"])
        vs_o9 = paired_delta(d, w, lambda r: 1 <= r["sym_first_hit"] <= 9, n_draws=n_draws, boot_seed=boot_seed)
        vs_t1 = paired_delta(d, w, lambda r: r["sym_first_hit"] == 1, n_draws=n_draws, boot_seed=boot_seed)
        vs_pool = paired_delta(d, w, lambda r: bool(r["pool_oracle_hit"]), n_draws=n_draws, boot_seed=boot_seed)
        return {
            "stratum": label,
            "num_targets": len({r["target_id"] for r in d}),
            "n": n,
            "wide_oracle9_pct": round(100.0 * w_o9 / n, 2) if n else 0.0,
            "r5_oracle9_pct": round(100.0 * d_o9 / n, 2) if n else 0.0,
            "vs_wide_oracle9": vs_o9,
            "wide_oracle_pool_pct": round(100.0 * w_pool / n, 2) if n else 0.0,
            "r5_oracle_pool_pct": round(100.0 * d_pool / n, 2) if n else 0.0,
            "vs_wide_oracle_pool": vs_pool,
            "wide_top1_sym_pct": round(100.0 * w_t1 / n, 2) if n else 0.0,
            "r5_top1_sym_pct": round(100.0 * d_t1 / n, 2) if n else 0.0,
            "vs_wide_top1_sym": vs_t1,
        }

    rot13 = _subset_cmp("rot13plus_24", lambda r: bool(r["rot13plus_target"]))
    pooled = _subset_cmp("pooled_121", lambda _r: True)
    passed = bool(
        rot13["vs_wide_oracle9"]["gains"] > rot13["vs_wide_oracle9"]["losses"]
        and pooled["vs_wide_top1_sym"]["ci95_pp"][0] >= SAFETY_CI_LOWER_LIMIT_PP
    )
    return {
        "passed": passed,
        "rot13plus_24": rot13,
        "pooled_121": pooled,
    }


def _fmt_vs(vs: dict | None, is_base: bool = False) -> str:
    if is_base:
        return "baseline"
    if not vs:
        return "N/A"
    return f"{vs['gains']}/{vs['losses']}, {vs['delta_pp']:+.2f} [{vs['ci95_pp'][0]:+.2f}, {vs['ci95_pp'][1]:+.2f}]"


def render_results_md(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Panel v2 GPU Frozen-Pool Validation & Ablation Results")
    lines.append("")
    lines.append(
        f"- **Cohort**: {summary['num_targets']} targets × {len(summary['seeds'])} seeds `{summary['seeds']}` "
        f"= {summary['num_targets'] * len(summary['seeds'])} attempts/arm"
    )
    lines.append(
        f"- **Sealing**: Phase 1 sealed `{summary['sealed_receipt']['primary_run']['total_tasks']}` "
        f"`empirical_pool.json` digests (`missing = {summary['sealed_receipt']['primary_run']['missing_pools']}`) "
        f"before opening `crystal_ligand_heavy.json`."
    )
    lines.append(f"- **Promoted Arms (`A8_promoted_combined`)**: `{summary['promoted_arms']}`")
    lines.append("")
    lines.append("## 1. Safety & Mechanism Gate Decisions")
    lines.append("")
    lines.append("| Arm | Baseline | Safety Gate | Mechanism Gate | Promoted | Pooled Δ Top-1 (G/L, Δ pp, 95% CI) | Top-1 Clash (<0.75) % |")
    lines.append("| --- | --- | --- | --- | --- | --- | ---: |")
    pooled_arms = {a["arm"]: a for a in summary["strata"]["pooled_121"]["arms"]}
    for arm in summary["arm_names"]:
        if arm == "A0_core_v1_coarse":
            a = pooled_arms[arm]
            lines.append(
                f"| `{arm}` | — | baseline | — | — | baseline | {a['top1_clash_lt_75_pct']:.2f}% |"
            )
            continue
        sg = summary["safety_gates"][arm]
        mg = summary["mechanism_gates"].get(arm)
        mg_str = ("PASS" if mg["passed"] else "FAIL") if mg is not None else "—"
        prom_str = "YES" if arm in summary["promoted_arms"] else ("COMBINED" if arm == PROMOTED_ARM else "no")
        base_lbl = "A0" if arm == "A1_R1_fine_pool50" else "A1"
        lines.append(
            f"| `{arm}` | `{base_lbl}` | {'PASS' if sg['passed'] else 'FAIL'} | {mg_str} | {prom_str} | "
            f"{_fmt_vs(sg['vs_baseline'])} | {sg['arm_clash_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("## 2. Stratified Metrics Across All 5 Cohorts")
    lines.append("")
    for sname in STRATA_NAMES:
        st = summary["strata"][sname]
        lines.append(f"### `{sname}` ({st['num_targets']} targets, {st['arms'][0]['n']} attempts/arm)")
        lines.append("")
        lines.append("| Arm | Fails | T1 Sym (%) | T3 (%) | T9 (%) | Pool Oracle (%) | MRR | T1 Dir (%) | Clash<0.75 (%) | vs A1 (G/L, Δ pp, 95% CI) | vs A0 (G/L, Δ pp, 95% CI) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for a in st["arms"]:
            lines.append(
                f"| `{a['arm']}` | {a['failures']} | {a['top1_sym']} ({a['top1_sym_pct']:.2f}) | "
                f"{a['top3_sym_pct']:.2f} | {a['top9_sym_pct']:.2f} | {a['pool_oracle_pct']:.2f} | "
                f"{a['mrr_sym']:.4f} | {a['top1_direct_pct']:.2f} | {a['top1_clash_lt_75_pct']:.2f} | "
                f"{_fmt_vs(a['vs_A1_top1_sym'], a['arm'] == 'A1_R1_fine_pool50')} | "
                f"{_fmt_vs(a['vs_A0_top1_sym'], a['arm'] == 'A0_core_v1_coarse')} |"
            )
        lines.append("")

    if summary.get("r5_comparison") is not None:
        r5 = summary["r5_comparison"]
        lines.append("## 3. R5 Comparison (`resident-dof-v2` vs `resident-wide@1`)")
        lines.append("")
        lines.append(f"- **R5 Gate**: {'PASS' if r5['passed'] else 'FAIL'}")
        for key in ("rot13plus_24", "pooled_121"):
            sub = r5[key]
            lines.append(
                f"- `{key}` ({sub['num_targets']} targets, {sub['n']} attempts): "
                f"oracle@9 `{sub['wide_oracle9_pct']:.2f}% -> {sub['r5_oracle9_pct']:.2f}%` ({_fmt_vs(sub['vs_wide_oracle9'])}); "
                f"oracle@pool `{sub['wide_oracle_pool_pct']:.2f}% -> {sub['r5_oracle_pool_pct']:.2f}%`; "
                f"Top-1 `{sub['wide_top1_sym_pct']:.2f}% -> {sub['r5_top1_sym_pct']:.2f}%` ({_fmt_vs(sub['vs_wide_top1_sym'])})"
            )
        lines.append("")
    return "\n".join(lines)


def analyze_panel_v2_pools(
    panel_manifest: Path,
    targets_root: Path,
    runs_dir: Path,
    out_dir: Path,
    seeds: list[int],
    r5_runs_dir: Path | None = None,
    unpolished_runs_dir: Path | None = None,
    subset_ids: set[str] | None = None,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    metal_weight: float = METAL_COORD_WEIGHT,
    use_rdkit: bool = True,
) -> dict:
    """Run two-phase pre-label-sealed frozen-pool evaluation and write output artifacts."""
    targets_meta = load_panel_manifest(panel_manifest)
    if subset_ids is not None:
        missing = subset_ids - set(targets_meta.keys())
        if missing:
            raise ValueError(f"Unknown subset target IDs: {sorted(missing)}")
        targets_meta = {k: targets_meta[k] for k in sorted(subset_ids)}

    target_ids = sorted(targets_meta.keys())
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Phase 1: Pre-Label Sealing ----------
    t_seal0 = time.perf_counter()
    primary_meta, primary_recs = _seal_run_dir(runs_dir, target_ids, seeds, "primary")
    r5_meta = None
    r5_recs: list[dict] = []
    if r5_runs_dir is not None:
        r5_meta, r5_recs = _seal_run_dir(r5_runs_dir, target_ids, seeds, "r5_dof_v2")
    unpol_meta = None
    unpol_recs: list[dict] = []
    if unpolished_runs_dir is not None:
        unpol_meta, unpol_recs = _seal_run_dir(unpolished_runs_dir, target_ids, seeds, "unpolished")
    seal_wall_s = round(time.perf_counter() - t_seal0, 3)

    sealed_receipt = {
        "schema_version": "panel-v2-gpu-pool-receipt-v1",
        "panel_manifest": str(panel_manifest),
        "panel_manifest_sha256": sha256_file(panel_manifest),
        "seeds": seeds,
        "num_targets": len(target_ids),
        "seal_wall_s": seal_wall_s,
        "primary_run": primary_meta,
        "r5_run": r5_meta,
        "unpolished_run": unpol_meta,
        "tasks": primary_recs,
        "r5_tasks": r5_recs if r5_meta is not None else None,
        "unpolished_tasks": unpol_recs if unpol_meta is not None else None,
    }
    (out_dir / "sealed_pool_receipt.json").write_text(
        json.dumps(sealed_receipt, indent=2) + "\n", encoding="utf-8"
    )

    # ---------- Phase 2: Post-Seal Evaluation ----------
    t_eval0 = time.perf_counter()

    def _load_verified_pools(recs: list[dict]) -> dict[tuple[str, int], list[dict]]:
        loaded: dict[tuple[str, int], list[dict]] = {}
        for rec in recs:
            if rec["status"] != "ok":
                continue
            p = Path(rec["pool_path"])
            if sha256_file(p) != rec["pool_sha256"]:
                raise RuntimeError(f"Sealed empirical_pool.json hash drift for {rec['task_id']}")
            raw = json.loads(p.read_text(encoding="utf-8"))
            loaded[(rec["target_id"], int(rec["seed"]))] = normalize_pool_candidates(raw)
        return loaded

    pools_by_task = _load_verified_pools(primary_recs)
    r5_pools_by_task = _load_verified_pools(r5_recs) if r5_meta is not None else None
    unpol_pools_by_task = _load_verified_pools(unpol_recs) if unpol_meta is not None else None

    # Load crystal reference geometry, chiral/symmetry automorphisms, and receptor metals
    ref_cache: dict[str, tuple[list[tuple[float, float, float]], list[tuple[int, ...]], list[tuple[str, tuple[float, float, float]]]]] = {}
    auto_backends: dict[str, int] = {}
    for tid in target_ids:
        tdir = targets_root / tid
        c_serials, c_coords, _c_elems, _c_names = load_heavy_crystal(tdir / "crystal_ligand_heavy.json")
        perms, backend = compute_heavy_automorphisms(
            tdir / "ligand.fdmol",
            tdir / "ligand.pdbqt",
            c_serials,
            crystal_coords=c_coords,
            use_rdkit=use_rdkit,
        )
        auto_backends[backend] = auto_backends.get(backend, 0) + 1
        metals = (
            load_receptor_metal_coords(tdir / "receptor.pdbqt")
            if is_metal_target(targets_meta[tid])
            else []
        )
        ref_cache[tid] = (c_coords, perms, metals)

    rows: list[dict] = []
    for tid in target_ids:
        ref_coords, perms, metals = ref_cache[tid]
        meta = targets_meta[tid]
        for seed in seeds:
            cands = pools_by_task.get((tid, seed))
            for arm in PRE_REGISTERED_ARMS:
                rows.append(
                    _eval_task_for_arm(
                        arm,
                        tid,
                        seed,
                        meta,
                        cands,
                        ref_coords,
                        perms,
                        metals,
                        metal_weight=metal_weight,
                    )
                )

    # Optional unpolished baseline clash count for R2 before/after comparison
    unpolished_clash_top1: dict | None = None
    if unpol_pools_by_task is not None:
        unpol_rows = []
        for tid in target_ids:
            ref_coords, perms, metals = ref_cache[tid]
            meta = targets_meta[tid]
            for seed in seeds:
                unpol_rows.append(
                    _eval_task_for_arm(
                        "A1_R1_fine_pool50",
                        tid,
                        seed,
                        meta,
                        unpol_pools_by_task.get((tid, seed)),
                        ref_coords,
                        perms,
                        metals,
                        metal_weight=metal_weight,
                    )
                )
        n_u = len(unpol_rows)
        c_u = sum(1 for r in unpol_rows if r["top1_clash_lt_75"])
        unpolished_clash_top1 = {
            "n": n_u,
            "top1_clash_lt_75": c_u,
            "top1_clash_lt_75_pct": round(100.0 * c_u / n_u, 2) if n_u else 0.0,
        }

    # Summarize pre-registered arms across all 5 strata to decide promotion
    pre_strata = {
        sname: summarize_stratum(
            rows,
            list(PRE_REGISTERED_ARMS),
            sname,
            n_draws=bootstrap_draws,
            boot_seed=bootstrap_seed,
        )
        for sname in STRATA_NAMES
    }
    polish_diag = _collect_polish_diagnostics(pools_by_task)
    pooled_pre = {a["arm"]: a for a in pre_strata["pooled_121"]["arms"]}

    safety_gates: dict[str, dict] = {}
    safety_gates["A1_R1_fine_pool50"] = evaluate_safety_gate(
        pooled_pre["A1_R1_fine_pool50"],
        pooled_pre["A0_core_v1_coarse"],
        pooled_pre["A1_R1_fine_pool50"]["vs_A0_top1_sym"],
    )
    for arm in ADDITIVE_ARMS:
        safety_gates[arm] = evaluate_safety_gate(
            pooled_pre[arm],
            pooled_pre["A1_R1_fine_pool50"],
            pooled_pre[arm]["vs_A1_top1_sym"],
        )

    mechanism_gates = evaluate_mechanism_gates(
        rows,
        pre_strata,
        polish_diag=polish_diag,
        unpolished_clash_top1=unpolished_clash_top1,
    )

    promoted_arms = tuple(
        arm
        for arm in ADDITIVE_ARMS
        if safety_gates[arm]["passed"] and mechanism_gates[arm]["passed"]
    )

    # Evaluate automatic promoted combination (`A8_promoted_combined`)
    for tid in target_ids:
        ref_coords, perms, metals = ref_cache[tid]
        meta = targets_meta[tid]
        for seed in seeds:
            cands = pools_by_task.get((tid, seed))
            rows.append(
                _eval_task_for_arm(
                    PROMOTED_ARM,
                    tid,
                    seed,
                    meta,
                    cands,
                    ref_coords,
                    perms,
                    metals,
                    promoted_arms=promoted_arms,
                    metal_weight=metal_weight,
                )
            )

    all_arm_names = [*PRE_REGISTERED_ARMS, PROMOTED_ARM]
    strata = {
        sname: summarize_stratum(
            rows,
            all_arm_names,
            sname,
            n_draws=bootstrap_draws,
            boot_seed=bootstrap_seed,
        )
        for sname in STRATA_NAMES
    }
    pooled_all = {a["arm"]: a for a in strata["pooled_121"]["arms"]}
    safety_gates[PROMOTED_ARM] = evaluate_safety_gate(
        pooled_all[PROMOTED_ARM],
        pooled_all["A1_R1_fine_pool50"],
        pooled_all[PROMOTED_ARM]["vs_A1_top1_sym"],
    )

    r5_comparison = None
    if r5_pools_by_task is not None:
        wide_a1_rows = [r for r in rows if r["arm"] == "A1_R1_fine_pool50"]
        r5_comparison = _evaluate_r5_comparison(
            wide_a1_rows,
            r5_pools_by_task,
            targets_meta,
            seeds,
            ref_cache,
            n_draws=bootstrap_draws,
            boot_seed=bootstrap_seed,
            metal_weight=metal_weight,
        )

    eval_wall_s = round(time.perf_counter() - t_eval0, 3)

    summary = {
        "schema_version": "panel-v2-gpu-ablation-summary-v1",
        "panel_manifest": str(panel_manifest),
        "panel_manifest_sha256": sealed_receipt["panel_manifest_sha256"],
        "num_targets": len(target_ids),
        "seeds": seeds,
        "arm_names": all_arm_names,
        "arm_weights": {
            "pb_wall_76": PB_WALL_WEIGHT,
            "metal_coord": metal_weight,
            "hbond_geom_resid": HBOND_RESID_WEIGHT,
            "torsion_strain_hinge": TORSION_HINGE_WEIGHT,
            "support_log_n_unique_chains": -SUPPORT_LOG_WEIGHT,
            "vinardo_mix_alpha": VINARDO_MIX_WEIGHT,
        },
        "automorphism_backends": auto_backends,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": bootstrap_seed,
        "eval_wall_s": eval_wall_s,
        "sealed_receipt": {
            "primary_run": primary_meta,
            "r5_run": r5_meta,
            "unpolished_run": unpol_meta,
        },
        "promoted_arms": list(promoted_arms),
        "safety_gates": safety_gates,
        "mechanism_gates": mechanism_gates,
        "strata": strata,
        "r5_comparison": r5_comparison,
    }

    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "RESULTS.md").write_text(render_results_md(summary), encoding="utf-8")
    return summary


# ---------------- CLI Entry Point ----------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Panel v2 GPU Frozen-Pool Validation & Ablation Harness (`pack` + `analyze`)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser(
        "pack",
        help="Pack Panel v2 prepared inputs into a pre-label-sealed GPU screen bundle + tarball.",
    )
    p_pack.add_argument("--panel-manifest", type=Path, default=DEFAULT_PANEL_MANIFEST)
    p_pack.add_argument("--targets-root", type=Path, default=DEFAULT_TARGETS_ROOT)
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument(
        "--tarball",
        type=Path,
        default=None,
        help="Output .tar.gz path (default: <out-dir>/panel_v2_gpu_bundle.tar.gz; pass --no-tarball to skip)",
    )
    p_pack.add_argument("--no-tarball", action="store_true")
    p_pack.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p_pack.add_argument("--binary", type=Path, default=None, help="Optional release ferrumdock binary to copy into bin/ferrumdock")
    p_pack.add_argument("--remote-dir", type=str, default="~/ferrumdock_panel_v2_gpu")
    p_pack.add_argument("--subset-targets", type=str, default=None, help="Optional comma-separated target IDs")

    p_an = sub.add_parser(
        "analyze",
        help="Run two-phase pre-label-sealed frozen-pool ablation analysis on `empirical_pool.json` outputs.",
    )
    p_an.add_argument("--panel-manifest", type=Path, default=DEFAULT_PANEL_MANIFEST)
    p_an.add_argument("--targets-root", type=Path, default=DEFAULT_TARGETS_ROOT)
    p_an.add_argument("--runs-dir", type=Path, required=True, help="Primary screen output dir containing tasks/<tid>__s<seed>/empirical_pool.json")
    p_an.add_argument("--r5-runs-dir", type=Path, default=None, help="Optional R5 (`resident-dof-v2`) screen output dir")
    p_an.add_argument("--unpolished-runs-dir", type=Path, default=None, help="Optional unpolished screen output dir for R2 before/after comparison")
    p_an.add_argument("--out-dir", type=Path, required=True)
    p_an.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p_an.add_argument("--subset-targets", type=str, default=None)
    p_an.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    p_an.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    p_an.add_argument("--metal-weight", type=float, default=METAL_COORD_WEIGHT)
    p_an.add_argument("--no-rdkit", action="store_true", help="Force pure-Python fdmol graph automorphism solver")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = parse_seeds(args.seeds)
    subset_ids = (
        {x.strip() for x in args.subset_targets.split(",") if x.strip()}
        if args.subset_targets
        else None
    )

    if args.command == "pack":
        tarball = None if args.no_tarball else (args.tarball or (args.out_dir / "panel_v2_gpu_bundle.tar.gz"))
        receipt = pack_panel_v2_bundle(
            panel_manifest=args.panel_manifest,
            targets_root=args.targets_root,
            out_dir=args.out_dir,
            tarball_path=tarball,
            seeds=seeds,
            binary_path=args.binary,
            remote_dir=args.remote_dir,
            subset_ids=subset_ids,
        )
        print(
            f"[pack OK] targets={receipt['num_targets']} tasks={receipt['num_screen_tasks']} "
            f"smoke={receipt['num_smoke_tasks']} verified_files={receipt['verified_input_files']}"
        )
        if receipt["tarball_path"]:
            print(
                f"  tarball: {receipt['tarball_path']} ({receipt['tarball_bytes']} bytes, "
                f"sha256={receipt['tarball_sha256']})"
            )
        print("  commands:")
        for k, cmd in receipt["commands"].items():
            print(f"    [{k}] {cmd}")
        return 0

    if args.command == "analyze":
        summary = analyze_panel_v2_pools(
            panel_manifest=args.panel_manifest,
            targets_root=args.targets_root,
            runs_dir=args.runs_dir,
            out_dir=args.out_dir,
            seeds=seeds,
            r5_runs_dir=args.r5_runs_dir,
            unpolished_runs_dir=args.unpolished_runs_dir,
            subset_ids=subset_ids,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
            metal_weight=args.metal_weight,
            use_rdkit=not args.no_rdkit,
        )
        print(
            f"[analyze OK] targets={summary['num_targets']} seeds={len(summary['seeds'])} "
            f"promoted={summary['promoted_arms']} out={args.out_dir}"
        )
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
