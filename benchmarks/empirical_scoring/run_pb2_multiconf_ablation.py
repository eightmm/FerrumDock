#!/usr/bin/env python3
"""PB2 (speed36) external 3D multi-conformer initialization & empirical refinement ablation.

Run with `data/local/chem-venv/bin/python` (RDKit 2026.9.3 + Meeko 0.8.0).

Strictly leak-free:
- Generates K=4 diverse 3D conformers ONLY from `*_ligand_start_conf.sdf`
  (RDKit ETKDGv3 + MMFF94s/UFF energy sort + heavy-atom RMSD >= 0.5 A diversity),
  using `tools/meeko_offline.py` (`rigid_macrocycles=True`).
- Never reads crystal coordinates (`*_ligand.sdf` or `crystal_ligand_heavy.json`)
  during conformer generation, docking, refinement, or cross-conformer pooling.
- Compares at strictly matched total search evaluation budget (32,768 evals):
    M0_single_default:      1 conf x 32,768, `--pose-ranking default`
    M1_single_wide_core:    1 conf x 32,768, `--pose-ranking empirical-core-v1`
    M2_single_wide_refine:  1 conf x 32,768, `--pose-ranking empirical-core-v1-refine`
    M3_multiconf4_wide_core:   4 confs x 8,192 (=32,768), pooled & ranked by empirical-core-v1
    M4_multiconf4_wide_refine: 4 confs x 8,192 (=32,768), empirical BFGS refined, pooled & ranked
- Post-seal label pass reports BOTH direct receptor-frame RMSD and RDKit
  symmetry-aware heavy-atom RMSD <= 2.0 A, paired target-cluster bootstrap 95% CIs,
  all seeds and failures in denominators, and wall-time overhead.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "benchmarks" / "posebusters_v2"))

import meeko_offline as pi  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem, rdMolAlign  # noqa: E402


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261224
) -> list[float]:
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return [
        round(draws[int(0.025 * (n_draws - 1))], 2),
        round(draws[int(0.975 * (n_draws - 1))], 2),
    ]


def parse_pdbqt_models(path: Path) -> list[dict[int, tuple[float, float, float]]]:
    models: list[dict[int, tuple[float, float, float]]] = []
    cur: dict[int, tuple[float, float, float]] = {}
    in_model = False
    for line in path.read_text().splitlines():
        if line.startswith("MODEL "):
            in_model = True
            cur = {}
        elif line.startswith("ENDMDL"):
            models.append(cur)
            in_model = False
        elif in_model and line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            serial = int(line[6:11])
            cur[serial] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return models


def parse_fdmol_serials(path: Path) -> list[int]:
    # Read serial order from referenced pdbqt
    pdbqt_name = None
    for line in path.read_text().splitlines():
        if line.startswith("pdbqt "):
            pdbqt_name = line.split(None, 1)[1].strip()
            break
    assert pdbqt_name is not None
    serials = []
    for line in (path.parent / pdbqt_name).read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            serials.append(int(line[6:11]))
    return serials


def rmsd_coords(a: list[tuple[float, float, float]], b: list[tuple[float, float, float]]) -> float:
    s = 0.0
    for (x, y, z), (u, v, w) in zip(a, b, strict=True):
        s += (x - u) ** 2 + (y - v) ** 2 + (z - w) ** 2
    return math.sqrt(s / len(a))


def has_flexible_ring(sdf_path: Path) -> bool:
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    if mol is None:
        return False
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) >= 5 and not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            return True
    return False


def generate_conformers(
    tid: str, start_sdf: Path, orig_target_dir: Path, conf_dir: Path, k_confs: int = 4
) -> tuple[list[Path], float]:
    """Generate up to `k_confs` prepared fdmol conformers strictly from `start_sdf`.
    Conformer 0 is always the original prepared `ligand.fdmol`.
    """
    t0 = time.perf_counter()
    orig_fdmol = orig_target_dir / "ligand.fdmol"
    orig_serials = parse_fdmol_serials(orig_fdmol)
    confs = [orig_fdmol]
    conf_dir.mkdir(parents=True, exist_ok=True)

    mol_start = Chem.SDMolSupplier(str(start_sdf), sanitize=True, removeHs=False, strictParsing=True)[0]
    if mol_start is None:
        return confs, (time.perf_counter() - t0) * 1000.0

    mol_h = Chem.AddHs(mol_start, addCoords=True)
    # Keep conformer 0 as reference for diversity checks (NOT crystal!)
    mol_gen = Chem.Mol(mol_h)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261224
    params.useRandomCoords = True
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_gen, numConfs=24, params=params))

    # Score & optimize generated conformers by MMFF94s (fallback UFF)
    scored_cids: list[tuple[float, int]] = []
    has_mmff = AllChem.MMFFHasAllMoleculeParams(mol_gen)
    for cid in cids:
        try:
            if has_mmff:
                props = AllChem.MMFFGetMoleculeProperties(mol_gen, mmffVariant="MMFF94s")
                ff = AllChem.MMFFGetMoleculeForceField(mol_gen, props, confId=cid)
            else:
                ff = AllChem.UFFGetMoleculeForceField(mol_gen, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=100)
                e = float(ff.CalcEnergy())
            else:
                e = 0.0
            if math.isfinite(e):
                scored_cids.append((e, cid))
        except Exception:
            continue
    scored_cids.sort(key=lambda x: x[0])

    # Build a combined heavy-atom molecule for fast aligned RMSD diversity filtering
    mol_no_h_ref = Chem.RemoveHs(mol_h)
    mol_no_h_gen = Chem.RemoveHs(mol_gen)
    selected_mols = [mol_no_h_ref]
    chosen_cids: list[int] = []
    for _, cid in scored_cids:
        if len(chosen_cids) >= k_confs - 1:
            break
        cand_no_h = Chem.Mol(mol_no_h_gen)
        # Keep only this conformer in cand_no_h
        keep_conf = Chem.Conformer(mol_no_h_gen.GetConformer(cid))
        cand_no_h.RemoveAllConformers()
        cand_no_h.AddConformer(keep_conf, assignId=True)
        diverse = True
        for prev in selected_mols:
            try:
                r = rdMolAlign.GetBestRMS(cand_no_h, prev)
            except Exception:
                r = rdMolAlign.AlignMol(Chem.Mol(cand_no_h), prev)
            if r < 0.5:
                diverse = False
                break
        if diverse:
            chosen_cids.append(cid)
            selected_mols.append(cand_no_h)

    # Backfill from lowest energy if fewer than k_confs - 1 passed diversity cutoff
    for _, cid in scored_cids:
        if len(chosen_cids) >= k_confs - 1:
            break
        if cid not in chosen_cids:
            chosen_cids.append(cid)

    for idx, cid in enumerate(chosen_cids, start=1):
        single = Chem.Mol(mol_gen)
        c_copy = Chem.Conformer(mol_gen.GetConformer(cid))
        single.RemoveAllConformers()
        single.AddConformer(c_copy, assignId=True)
        try:
            lig_text, lig_bonds, lig_parents, lig_serial_of, _ = pi.prepare_ligand(
                single, rigid_macrocycles=True
            )
            lig_meta = {
                serial: (single.GetAtomWithIdx(i).GetFormalCharge(), single.GetAtomWithIdx(i).GetIsotope())
                for i, serial in lig_serial_of.items()
            }
            pdbqt_name = f"conf_{idx}.pdbqt"
            fdmol_name = f"conf_{idx}.fdmol"
            lig_bytes = lig_text.encode("ascii")
            (conf_dir / pdbqt_name).write_bytes(lig_bytes)
            fdmol_txt = pi.manifest_text(
                f"{tid}-ligand-conf{idx}",
                "ligand",
                lig_bytes,
                "posebusters-v2 ligand_start_conf.sdf ETKDGv3 multi-conf; RDKit AddHs; Meeko rigid_macrocycles=True",
                lig_parents,
                lig_bonds,
                lig_meta,
            ).replace("pdbqt ligand.pdbqt", f"pdbqt {pdbqt_name}")
            (conf_dir / fdmol_name).write_text(fdmol_txt, encoding="ascii")
            if parse_fdmol_serials(conf_dir / fdmol_name) == orig_serials:
                confs.append(conf_dir / fdmol_name)
        except Exception:
            continue

    return confs, (time.perf_counter() - t0) * 1000.0


def score_models_empirical_core_v1(
    rerank_bin: Path,
    tdir: Path,
    box: dict,
    all_serials: list[int],
    models: list[dict[int, tuple[float, float, float]]],
) -> list[float]:
    lines = []
    for idx, m in enumerate(models, start=1):
        toks = ["1", str(idx)]
        for s in all_serials:
            x, y, z = m[s]
            toks.extend([str(s), f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])
        lines.append(" ".join(toks))
    cmd = [
        str(rerank_bin),
        str(tdir),
        *map(str, box["center"] + box["size"]),
        "all-atom",
    ]
    proc = subprocess.run(
        cmd, input="\n".join(lines) + "\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=120
    )
    out_lines = proc.stdout.strip().splitlines()
    hdr = out_lines[0].split("\t")
    col = {k: i for i, k in enumerate(hdr)}
    scores = []
    for row in out_lines[1:]:
        parts = row.split("\t")
        # Exact empirical-core-v1 linear formula
        e = (
            float(parts[col["vina_inter"]])
            + float(parts[col["vina_intra"]])
            + 0.6 * float(parts[col["ionic_attract"]])
            + 0.4 * float(parts[col["ionic_repulse"]])
            + 0.15 * float(parts[col["hydrophobic_sat"]])
            + 0.3 * float(parts[col["halogen_bond"]])
        )
        scores.append(e)
    return scores


def symmetry_rmsd(
    model: dict[int, tuple[float, float, float]],
    crystal_by_ref_idx: list[tuple[float, float, float]],
    heavy_serials: list[int],
    serial_to_ref: dict[int, int],
    sym_perms: list[tuple[int, ...]],
) -> tuple[float, float]:
    # Direct RMSD (exact heavy serial -> crystal ref idx)
    m_by_ref = [None] * len(crystal_by_ref_idx)
    for s in heavy_serials:
        m_by_ref[serial_to_ref[s]] = model[s]
    direct = rmsd_coords(m_by_ref, crystal_by_ref_idx)
    best_sym = direct
    for perm in sym_perms:
        perm_coords = [m_by_ref[p] for p in perm]
        r = rmsd_coords(perm_coords, crystal_by_ref_idx)
        if r < best_sym:
            best_sym = r
    return direct, best_sym


def greedy_cluster_models(
    scored_models: list[tuple[float, dict[int, tuple[float, float, float]]]],
    heavy_serials: list[int],
    cutoff: float = 2.0,
    max_modes: int = 9,
) -> list[dict[int, tuple[float, float, float]]]:
    scored_models.sort(key=lambda x: x[0])
    kept: list[tuple[list[tuple[float, float, float]], dict[int, tuple[float, float, float]]]] = []
    for _, m in scored_models:
        if len(kept) >= max_modes:
            break
        hc = [m[s] for s in heavy_serials]
        if all(rmsd_coords(hc, prev_hc) >= cutoff for prev_hc, _ in kept):
            kept.append((hc, m))
    return [m for _, m in kept]


def run_dock(
    fd_bin: Path,
    rec_fdmol: Path,
    lig_fdmol: Path,
    box_json: Path,
    out_dir: Path,
    seed: int,
    budget: int,
    extra_flags: list[str],
) -> tuple[bool, float, list[dict[int, tuple[float, float, float]]]]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=240)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not (out_dir / "poses.pdbqt").is_file():
        shutil.rmtree(out_dir, ignore_errors=True)
        return False, dt_ms, []
    models = parse_pdbqt_models(out_dir / "poses.pdbqt")
    shutil.rmtree(out_dir, ignore_errors=True)
    return True, dt_ms, models


def eval_target_seed(args: tuple) -> list[dict]:
    (
        fd_bin,
        rerank_bin,
        tid,
        tdir,
        confs,
        conf_gen_ms,
        all_serials,
        heavy_serials,
        serial_to_ref,
        crystal_by_ref,
        sym_perms,
        seed,
        total_budget,
        work_root,
    ) = args
    box_json = tdir / "box.json"
    box = json.loads(box_json.read_text())
    rec_fdmol = tdir / "receptor.fdmol"
    orig_lig = confs[0]

    arm_specs = [
        ("M0_single_default", False, ["--pose-ranking", "default"]),
        ("M1_single_wide_core", False, ["--pose-ranking", "empirical-core-v1"]),
        (
            "M2_single_wide_refine",
            False,
            ["--pose-ranking", "empirical-core-v1-refine", "--empirical-refine-evals", "32"],
        ),
        ("M3_multiconf4_wide_core", True, ["--pose-ranking", "empirical-core-v1"]),
        (
            "M4_multiconf4_wide_refine",
            True,
            ["--pose-ranking", "empirical-core-v1-refine", "--empirical-refine-evals", "32"],
        ),
    ]

    results = []
    for arm, is_multi, flags in arm_specs:
        if not is_multi:
            ok, wall_ms, models = run_dock(
                fd_bin,
                rec_fdmol,
                orig_lig,
                box_json,
                work_root / f"{tid}_s{seed}_{arm}",
                seed,
                total_budget,
                flags,
            )
            n_confs_used = 1
        else:
            k = len(confs)
            per_conf_budget = total_budget // k
            pooled_models = []
            wall_ms = 0.0
            any_ok = False
            for ci, c_path in enumerate(confs):
                # Deterministic distinct seed per conformer derived from base seed
                c_seed = seed * 100 + ci
                c_ok, c_ms, c_models = run_dock(
                    fd_bin,
                    rec_fdmol,
                    c_path,
                    box_json,
                    work_root / f"{tid}_s{seed}_{arm}_c{ci}",
                    c_seed,
                    per_conf_budget,
                    flags,
                )
                wall_ms += c_ms
                if c_ok and c_models:
                    any_ok = True
                    pooled_models.extend(c_models)
            if any_ok and pooled_models:
                t_pool = time.perf_counter()
                scores = score_models_empirical_core_v1(rerank_bin, tdir, box, all_serials, pooled_models)
                models = greedy_cluster_models(
                    list(zip(scores, pooled_models, strict=True)), heavy_serials, cutoff=2.0, max_modes=9
                )
                wall_ms += (time.perf_counter() - t_pool) * 1000.0
                ok = bool(models)
            else:
                ok = False
                models = []
            n_confs_used = k

        if not ok or not models:
            results.append(
                {
                    "target": tid,
                    "arm": arm,
                    "seed": seed,
                    "status": "failed",
                    "n_confs": n_confs_used,
                    "conf_gen_ms": round(conf_gen_ms, 2) if is_multi else 0.0,
                    "direct_first_hit": 0,
                    "sym_first_hit": 0,
                    "direct_top1_rmsd": float("nan"),
                    "sym_top1_rmsd": float("nan"),
                    "modes": 0,
                    "wall_ms": round(wall_ms, 2),
                }
            )
            continue

        # Post-seal label pass (both direct and symmetry-aware RMSD)
        dir_hit = sym_hit = 0
        dir_t1 = sym_t1 = float("nan")
        for rk, m in enumerate(models, 1):
            dr, sr = symmetry_rmsd(m, crystal_by_ref, heavy_serials, serial_to_ref, sym_perms)
            if rk == 1:
                dir_t1, sym_t1 = dr, sr
            if dir_hit == 0 and dr <= 2.0:
                dir_hit = rk
            if sym_hit == 0 and sr <= 2.0:
                sym_hit = rk
        results.append(
            {
                "target": tid,
                "arm": arm,
                "seed": seed,
                "status": "ok",
                "n_confs": n_confs_used,
                "conf_gen_ms": round(conf_gen_ms, 2) if is_multi else 0.0,
                "direct_first_hit": dir_hit,
                "sym_first_hit": sym_hit,
                "direct_top1_rmsd": round(dir_t1, 4),
                "sym_top1_rmsd": round(sym_t1, 4),
                "modes": len(models),
                "wall_ms": round(wall_ms, 2),
            }
        )
    return results


def summarize(cohort: list[str], arms: list[str], rows: list[dict], metric_key: str, base_arm: str) -> list[dict]:
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    base_pt: dict[str, list[int]] = {}
    for r in by_arm[base_arm]:
        base_pt.setdefault(r["target"], []).append(1 if r["status"] == "ok" and r[metric_key] == 1 else 0)
    base_med = statistics.median(r["wall_ms"] for r in by_arm[base_arm])

    out = []
    for arm in arms:
        rs = by_arm[arm]
        n = len(rs)
        fails = sum(1 for r in rs if r["status"] != "ok")
        t1 = sum(1 for r in rs if r["status"] == "ok" and r[metric_key] == 1)
        t3 = sum(1 for r in rs if r["status"] == "ok" and 0 < r[metric_key] <= 3)
        t9 = sum(1 for r in rs if r["status"] == "ok" and 0 < r[metric_key] <= 9)
        mrr = sum(
            (1.0 / r[metric_key]) if (r["status"] == "ok" and r[metric_key] > 0) else 0.0 for r in rs
        ) / n
        med_ms = statistics.median(r["wall_ms"] for r in rs)
        ovhd = 100.0 * (med_ms - base_med) / base_med if base_med > 0 else 0.0
        pt: dict[str, list[int]] = {}
        for r in rs:
            pt.setdefault(r["target"], []).append(1 if r["status"] == "ok" and r[metric_key] == 1 else 0)
        g = l = 0
        per_t = []
        for t in cohort:
            dl = [a - b for a, b in zip(pt[t], base_pt[t], strict=True)]
            g += sum(1 for x in dl if x == 1)
            l += sum(1 for x in dl if x == -1)
            per_t.append((sum(dl), len(dl)))
        ci = bootstrap_ci_pp(per_t)
        out.append(
            {
                "arm": arm,
                "n": n,
                "failures": fails,
                "top1": t1,
                "top1_pct": round(100.0 * t1 / n, 2),
                "top3": t3,
                "top9": t9,
                "mrr": round(mrr, 4),
                "median_wall_ms": round(med_ms, 1),
                "wall_overhead_pct": round(ovhd, 2),
                f"vs_{base_arm}": {
                    "gains": g,
                    "losses": l,
                    "delta_pp": round(100.0 * (g - l) / n, 2),
                    "ci95_pp": ci,
                },
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/ferrumdock")
    parser.add_argument("--rerank-bin", type=Path, default=REPO / "target/release/examples/empirical_rerank_pool")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=REPO / "data/local/posebusters_v2/pocket-v1-recheck/raw",
    )
    parser.add_argument("--max-targets", type=int, default=40)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    pi.load_backend()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    man = json.loads(args.manifest.read_text())
    ready = [t for t in man["targets"] if t.get("prep_status") == "prepared"]

    # Filter to flexible non-aromatic-ring targets (where 3D ring conformer diversity applies)
    flex_targets = [
        t for t in ready if has_flexible_ring(args.raw_root / t["target_id"] / f"{t['target_id']}_ligand_start_conf.sdf")
    ]
    flex_targets.sort(key=lambda t: t["target_id"])
    if args.max_targets > 0 and args.max_targets < len(flex_targets):
        step = len(flex_targets) / float(args.max_targets)
        selected = [flex_targets[int(i * step)] for i in range(args.max_targets)]
    else:
        selected = flex_targets

    work_root = Path(tempfile.mkdtemp(prefix="fd-pb2-multiconf-"))
    conf_root = work_root / "confs"
    try:
        # Prepare conformers + post-seal reference geometry structures
        target_payloads = []
        conf_counts = []
        for t in selected:
            tid = t["target_id"]
            tdir = Path(t["target_dir"])
            start_sdf = args.raw_root / tid / f"{tid}_ligand_start_conf.sdf"
            confs, conf_ms = generate_conformers(tid, start_sdf, tdir, conf_root / tid, k_confs=4)
            conf_counts.append(len(confs))

            all_serials = parse_fdmol_serials(tdir / "ligand.fdmol")
            gm = json.loads((tdir / "ligand_graph_map.json").read_text())
            serial_to_ref = {int(k): int(v) for k, v in gm["heavy_serial_to_ref_atom_idx"].items()}
            heavy_serials = sorted(serial_to_ref.keys())
            crys_raw = json.loads((tdir / "crystal_ligand_heavy.json").read_text())
            crystal_by_ref = [None] * len(heavy_serials)
            for c in crys_raw:
                crystal_by_ref[serial_to_ref[int(c["serial"])]] = tuple(map(float, c["coords"]))
            ref_mol = Chem.RemoveHs(
                Chem.SDMolSupplier(str(gm["ref_sdf"]), sanitize=True, removeHs=False)[0]
            )
            sym_perms = list(ref_mol.GetSubstructMatches(ref_mol, uniquify=False, maxMatches=4096))
            if not sym_perms:
                sym_perms = [tuple(range(len(heavy_serials)))]
            target_payloads.append(
                (tid, tdir, confs, conf_ms, all_serials, heavy_serials, serial_to_ref, crystal_by_ref, sym_perms)
            )

        print(
            f"[PB2 multiconf prep] targets={len(target_payloads)} "
            f"confs_per_target min={min(conf_counts)} med={statistics.median(conf_counts):.1f} max={max(conf_counts)}",
            flush=True,
        )

        jobs = [
            (
                args.binary,
                args.rerank_bin,
                *payload,
                s,
                args.budget,
                work_root,
            )
            for payload in target_payloads
            for s in seeds
        ]
        t0 = time.perf_counter()
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for chunk in ex.map(eval_target_seed, jobs):
                rows.extend(chunk)
        elapsed = time.perf_counter() - t0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    arms = [
        "M0_single_default",
        "M1_single_wide_core",
        "M2_single_wide_refine",
        "M3_multiconf4_wide_core",
        "M4_multiconf4_wide_refine",
    ]
    cohort = [p[0] for p in target_payloads]
    sum_sym_m0 = summarize(cohort, arms, rows, "sym_first_hit", "M0_single_default")
    sum_dir_m0 = summarize(cohort, arms, rows, "direct_first_hit", "M0_single_default")
    sum_sym_m1 = summarize(cohort, arms, rows, "sym_first_hit", "M1_single_wide_core")

    print(f"\n[PB2 Multi-Conformer] targets={len(cohort)} seeds={len(seeds)} attempts/arm={len(cohort)*len(seeds)} wall={elapsed:.1f}s")
    print("Symmetry-aware RMSD <= 2.0 A:")
    print(f"{'Arm':26s} | {'T1':>4s} {'%':>6s} {'T3':>4s} {'T9':>4s} {'MRR':>6s} | {'Med ms':>7s} {'Ovhd%':>6s} | {'vs M0 (G/L, d pp, CI95)':>28s}")
    print("-" * 110)
    for rec in sum_sym_m0:
        c = rec["vs_M0_single_default"]
        print(
            f"{rec['arm']:26s} | {rec['top1']:4d} {rec['top1_pct']:6.2f} {rec['top3']:4d} {rec['top9']:4d} {rec['mrr']:6.4f} | "
            f"{rec['median_wall_ms']:7.1f} {rec['wall_overhead_pct']:+6.1f} | "
            f"{c['gains']:3d}/{c['losses']:<3d} {c['delta_pp']:+6.2f} [{c['ci95_pp'][0]:+5.2f},{c['ci95_pp'][1]:+5.2f}]"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(
            {
                "cohort": cohort,
                "seeds": seeds,
                "arms": arms,
                "budget": args.budget,
                "conf_counts": dict(zip(cohort, conf_counts, strict=True)),
                "wall_s": round(elapsed, 2),
                "summary_sym_vs_m0": sum_sym_m0,
                "summary_direct_vs_m0": sum_dir_m0,
                "summary_sym_vs_m1": sum_sym_m1,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
