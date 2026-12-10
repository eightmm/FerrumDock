#!/usr/bin/env python3
"""GPU CUDA search policy sweep harness for T04 (Resident CSA vs MC), T11 (opt00 vs opt01), and 13+ torsion scaling.

Reuses prepared target validation from benchmarks/compare_engines.py and computes
Direct heavy-atom receptor-frame RMSD plus RDKit chirality-aware Symmetry RMSD
(<= 2.0 A), retaining timeouts and failures in planned denominators.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import fcntl
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
import compare_engines as ce

RMSD_THRESHOLD = 2.0
DEFAULT_TIMEOUT_S = 150
DEFAULT_GPU_LOCK = Path("/tmp/fd-gpu-bench.lock")

ARMS: dict[str, list[str]] = {
    "rmc_c128_s30_opt00": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt00",
        "--exhaustiveness", "128", "--mc-steps", "30", "--local-evals", "128",
    ],
    "rmc_c128_s30_opt01": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt01",
        "--exhaustiveness", "128", "--mc-steps", "30", "--local-evals", "128",
    ],
    "rmc_c128_s60_opt00": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt00",
        "--exhaustiveness", "128", "--mc-steps", "60", "--local-evals", "128",
    ],
    "rmc_c128_s60_opt01": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt01",
        "--exhaustiveness", "128", "--mc-steps", "60", "--local-evals", "128",
    ],
    "rmc_c256_s30_opt00": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt00",
        "--exhaustiveness", "256", "--mc-steps", "30", "--local-evals", "128",
    ],
    "rmc_c256_s60_opt00": [
        "--resident-mc", "--search-strategy", "mc", "--optimizer", "opt00",
        "--exhaustiveness", "256", "--mc-steps", "60", "--local-evals", "128",
    ],
    "rcsa_halton_opt00": [
        "--resident-csa", "--search-strategy", "csa", "--init-sampler", "halton", "--optimizer", "opt00",
        "--exhaustiveness", "64", "--mc-steps", "16", "--local-evals", "128",
    ],
}

PANEL_V2_ROW_RE = re.compile(
    r"^\|\s*`(?P<target>[a-z0-9]{4})`\s*\|\s*`(?P<origin>[^`]+)`\s*\|\s*`(?P<split>dev|held_out)`\s*"
    r"\|\s*(?P<source_set>[^|]+?)\s*\|\s*(?P<torsions>\d+)\s*\(`(?P<stratum>[^`]+)`\)\s*"
    r"\|\s*`(?P<pocket>[^`]+)`\s*\|\s*(?P<ions>[^|]+?)\s*\|\s*(?P<rights>[^|]+?)\s*"
    r"\|\s*`(?P<pdb_prefix>[0-9a-f]{12})`\s*\|$"
)


def parse_panel_v2_targets(summary_md: Path) -> dict[str, dict]:
    """Parse frozen panel_v2 target metadata from panel_v2_manifest_summary.md."""
    targets: dict[str, dict] = {}
    for raw in summary_md.read_text(encoding="utf-8").splitlines():
        m = PANEL_V2_ROW_RE.match(raw.strip())
        if not m:
            continue
        tid = m.group("target").lower()
        targets[tid] = {
            "split": m.group("split"),
            "origin": m.group("origin"),
            "ligand": {
                "active_torsions": int(m.group("torsions")),
                "torsion_stratum": m.group("stratum"),
            },
            "pocket": {"pocket_type": m.group("pocket")},
        }
    if not targets:
        raise ValueError(f"no panel_v2 rows found in {summary_md}")
    return targets


def percentile(values: list[float], q: float) -> float | None:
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
    return s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo)


def bootstrap_ci(target_rates: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261210) -> list[float] | None:
    if not target_rates:
        return None
    rng = random.Random(seed)
    n = len(target_rates)
    draws: list[float] = []
    for _ in range(n_draws):
        hits = total = 0
        for _ in range(n):
            h, t = target_rates[rng.randrange(n)]
            hits += h
            total += t
        draws.append(hits / total if total else 0.0)
    draws.sort()
    return [round(draws[int(0.025 * (n_draws - 1))] * 100.0, 2), round(draws[int(0.975 * (n_draws - 1))] * 100.0, 2)]


def rdkit_symmetry_permutations(target_dir: Path, heavy: list[int], reference: dict[int, tuple[float, float, float]]) -> tuple[list[tuple[int, ...]], str]:
    """Compute chirality-aware heavy-atom automorphisms from ligand.fdmol + crystal coordinates."""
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
        rw.AddAtom(Chem.Atom(pt.GetAtomicNumber(elem_by_serial[s].capitalize())))

    bond_map = {
        "single": Chem.BondType.SINGLE,
        "double": Chem.BondType.DOUBLE,
        "triple": Chem.BondType.TRIPLE,
        "aromatic": Chem.BondType.AROMATIC,
    }
    for line in (target_dir / "ligand.fdmol").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0] != "bond":
            continue
        a, b = int(parts[1]), int(parts[2])
        if a not in serial_to_idx or b not in serial_to_idx:
            continue
        ia, ib = serial_to_idx[a], serial_to_idx[b]
        if rw.GetBondBetweenAtoms(ia, ib) is not None:
            continue
        rw.AddBond(ia, ib, bond_map.get(parts[3], Chem.BondType.SINGLE))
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
    return [identity] + sorted(p for p in perms if p != identity), "rdkit_chiral_substruct"


def evaluate_poses(pose_path: Path, template: dict, heavy: list[int], reference: dict, perms: list[tuple[int, ...]]) -> dict:
    poses = ce.parse_poses(pose_path)
    if len(poses) > 9:
        raise ValueError(f"more than 9 returned poses ({len(poses)})")
    ref_xyz = [reference[s] for s in heavy]
    expected_set = set(heavy)
    rows: list[dict] = []
    for rank, (atoms, score) in enumerate(poses, 1):
        out_heavy = [i for i, (ident, _) in sorted(atoms.items()) if ident[1] not in ("H", "HD")]
        if set(out_heavy) != expected_set or any(atoms[s][0] != template[s][0] for s in heavy):
            raise ValueError("pose atom identity mismatch")
        pose_xyz = [atoms[s][1] for s in heavy]
        direct = math.sqrt(sum(math.dist(r, p) ** 2 for r, p in zip(ref_xyz, pose_xyz)) / len(heavy))
        sym = min(
            math.sqrt(sum(math.dist(ref_xyz[i], pose_xyz[j]) ** 2 for i, j in enumerate(perm)) / len(heavy))
            for perm in perms
        )
        rows.append({
            "rank": rank,
            "score": score,
            "direct": round(direct, 5),
            "sym": round(min(sym, direct), 5),
        })
    return {
        "pose_count": len(rows),
        "top1_direct_rmsd": rows[0]["direct"],
        "top9_direct_rmsd": min(r["direct"] for r in rows),
        "top1_sym_rmsd": rows[0]["sym"],
        "top9_sym_rmsd": min(r["sym"] for r in rows),
    }


def build_ferrumdock_cmd(ferrumdock_bin: str, arm: str, paths: dict[str, Path], out_dir: Path, seed: int) -> tuple[list[str], Path]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    argv = [
        ferrumdock_bin, "dock",
        "--backend", "cuda",
        "--scoring", "vina",
        "--receptor", str(paths["receptor_manifest"]),
        "--ligand", str(paths["ligand_manifest"]),
        "--box-json", str(paths["box"]),
        "--out-dir", str(out_dir),
        "--seed", str(seed),
        "--num-modes", "9",
        *ARMS[arm],
    ]
    return argv, out_dir / "poses.pdbqt"


def run_one(arm: str, tid: str, meta: dict, seed: int, tdir: Path, ferrumdock_bin: str, perms: list[tuple[int, ...]], sym_method: str, case: tuple, timeout_s: int) -> dict:
    paths, _, template, heavy, reference = case
    row = {
        "arm": arm,
        "target_id": tid,
        "seed": seed,
        "split": meta.get("split", "unknown"),
        "torsion_stratum": meta["ligand"]["torsion_stratum"],
        "active_torsions": meta["ligand"]["active_torsions"],
        "pocket_type": meta["pocket"]["pocket_type"],
        "sym_method": sym_method,
        "success": False,
        "failure_reason": None,
        "wall_seconds": None,
        "search_seconds": None,
        "kernel_seconds": None,
        "exit_code": None,
        "top1_direct_rmsd": None,
        "top9_direct_rmsd": None,
        "top1_sym_rmsd": None,
        "top9_sym_rmsd": None,
        "pose_count": 0,
    }
    with tempfile.TemporaryDirectory(prefix=f"fd-pol-{arm}-{tid}-{seed}-") as tmp:
        out_dir = Path(tmp) / "out"
        argv, pose_path = build_ferrumdock_cmd(ferrumdock_bin, arm, paths, out_dir, seed)
        t0 = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
            row["exit_code"] = res.returncode
            stderr_tail = (res.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            timed_out = True
            row["exit_code"] = -1
        finally:
            row["wall_seconds"] = round(time.perf_counter() - t0, 5)

        if timed_out:
            row["failure_reason"] = f"timeout_{timeout_s}s"
            return row
        if row["exit_code"] != 0:
            row["failure_reason"] = f"exit_{row['exit_code']}: {stderr_tail.strip()[:140]}"
            return row

        manifest_file = out_dir / "manifest.json"
        if manifest_file.is_file():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            t_ms = m.get("timing_ms", {})
            for k in ("search", "search_ms"):
                if isinstance(t_ms.get(k), (int, float)):
                    row["search_seconds"] = round(float(t_ms[k]) / 1000.0, 5)
                    break
            ce_meta = m.get("cuda_execution") or {}
            if isinstance(ce_meta.get("kernel_ms"), (int, float)):
                row["kernel_seconds"] = round(float(ce_meta["kernel_ms"]) / 1000.0, 5)

        if not pose_path.is_file():
            row["failure_reason"] = "missing_poses"
            return row
        try:
            row.update(evaluate_poses(pose_path, template, heavy, reference, perms))
        except Exception as exc:
            row["failure_reason"] = f"pose_validation: {exc}"
            return row
        row["success"] = True
        return row


def summarize_slice(rows: list[dict]) -> dict:
    n_planned = len(rows)
    completed = [r for r in rows if r["success"]]
    by_target: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_target[r["target_id"]].append(r)

    def metric(field: str) -> dict:
        hits = sum(1 for r in completed if isinstance(r.get(field), (int, float)) and r[field] <= RMSD_THRESHOLD)
        rates = [
            (sum(1 for rr in tr if rr["success"] and isinstance(rr.get(field), (int, float)) and rr[field] <= RMSD_THRESHOLD), len(tr))
            for tr in by_target.values()
        ]
        return {
            "hits": hits,
            "planned": n_planned,
            "pct": round(100.0 * hits / n_planned, 2) if n_planned else None,
            "ci95_pct": bootstrap_ci(rates),
        }

    walls = [float(r["wall_seconds"]) for r in rows if isinstance(r.get("wall_seconds"), (int, float))]
    searches = [float(r["search_seconds"]) for r in completed if isinstance(r.get("search_seconds"), (int, float))]
    kernels = [float(r["kernel_seconds"]) for r in completed if isinstance(r.get("kernel_seconds"), (int, float))]
    tot_wall = sum(walls)
    return {
        "n_targets": len(by_target),
        "n_planned": n_planned,
        "n_completed": len(completed),
        "n_failed": n_planned - len(completed),
        "failure_reasons": dict(Counter(r["failure_reason"] for r in rows if not r["success"] and r.get("failure_reason"))),
        "top1_direct": metric("top1_direct_rmsd"),
        "top9_direct": metric("top9_direct_rmsd"),
        "top1_sym": metric("top1_sym_rmsd"),
        "top9_sym": metric("top9_sym_rmsd"),
        "wall_median_s": round(statistics.median(walls), 4) if walls else None,
        "wall_p90_s": round(percentile(walls, 0.90), 4) if walls else None,
        "search_median_s": round(statistics.median(searches), 4) if searches else None,
        "kernel_median_s": round(statistics.median(kernels), 4) if kernels else None,
        "throughput_completed_per_hour": round(len(completed) * 3600.0 / tot_wall, 1) if tot_wall > 0 else None,
    }


def render_markdown(title: str, agg: dict, arms: list[str], meta: dict) -> str:
    lines = [
        f"# {title}",
        "",
        f"- **Split:** `{meta['split']}` | **Targets:** `{meta['n_targets']}` | **Seeds:** `{meta['seeds']}` | **Timeout:** `{meta['timeout_s']}s`",
        "",
        "## Overall",
        "",
        "| Arm | Completed / Planned | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | Wall Med / P90 (s) | Kernel Med (s) | Comp/h |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]

    def fhit(m: dict, ci: bool = False) -> str:
        s = f"{m['hits']}/{m['planned']} ({m['pct']:.1f}%)" if m["pct"] is not None else "0/0"
        return f"{s} [{m['ci95_pct'][0]:.1f}–{m['ci95_pct'][1]:.1f}%]" if ci and m["ci95_pct"] else s

    for arm in arms:
        s = agg["overall"].get(arm)
        if not s:
            continue
        w = f"{s['wall_median_s']:.3f} / {s['wall_p90_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
        k = f"{s['kernel_median_s']:.3f}" if s["kernel_median_s"] is not None else "n/a"
        thr = f"{s['throughput_completed_per_hour']:.0f}" if s["throughput_completed_per_hour"] is not None else "n/a"
        lines.append(
            f"| `{arm}` | {s['n_completed']}/{s['n_planned']} | {fhit(s['top1_direct'], True)} | "
            f"{fhit(s['top1_sym'], True)} | {fhit(s['top9_sym'])} | {w} | {k} | {thr} |"
        )

    lines.extend(["", "## By Split (`dev` vs `held_out`)", "",
                  "| Arm | Split | Completed / Planned | Top-1 Direct | Top-1 Sym | Top-9 Sym | Wall Med (s) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in arms:
        for sp, s in agg["by_split"].get(arm, {}).items():
            w = f"{s['wall_median_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
            lines.append(
                f"| `{arm}` | `{sp}` | {s['n_completed']}/{s['n_planned']} | {fhit(s['top1_direct'])} | "
                f"{fhit(s['top1_sym'])} | {fhit(s['top9_sym'])} | {w} |"
            )

    lines.extend(["", "## By Torsion Stratum", "",
                  "| Arm | Stratum | Planned | Top-1 Direct (%) | Top-1 Sym (%) | Top-9 Sym (%) | Wall Med (s) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in arms:
        for st, s in agg["by_stratum"].get(arm, {}).items():
            w = f"{s['wall_median_s']:.3f}" if s["wall_median_s"] is not None else "n/a"
            lines.append(
                f"| `{arm}` | `{st}` | {s['n_planned']} | {s['top1_direct']['pct'] or 0.0:.1f}% | "
                f"{s['top1_sym']['pct'] or 0.0:.1f}% | {s['top9_sym']['pct'] or 0.0:.1f}% | {w} |"
            )
    return "\n".join(lines) + "\n"


@contextlib.contextmanager
def gpu_lock(enabled: bool):
    if not enabled:
        yield
        return
    with DEFAULT_GPU_LOCK.open("w") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--panel-v2-summary", type=Path)
    parser.add_argument("--targets-dir", required=True, type=Path)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--split", default="dev", choices=("dev", "held_out", "all"), help="Panel split (default: dev)")
    parser.add_argument("--confirm-held-out", action="store_true", help="Required explicit acknowledgement when --split is held_out or all")
    parser.add_argument("--stratum", help="Optional torsion stratum filter (e.g. 13+)")
    parser.add_argument("--targets", help="Optional comma-separated target filter")
    parser.add_argument("--ferrumdock", required=True, type=Path)
    parser.add_argument("--out-jsonl", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--summary-md", required=True, type=Path)
    parser.add_argument("--title", default="CUDA Search Policy Sweep")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-gpu-lock", action="store_true")
    args = parser.parse_args()
    if args.split in ("held_out", "all") and not args.confirm_held_out:
        parser.error(f"--split {args.split} requires --confirm-held-out")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            sys.exit(f"unsupported arm: {a}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_targets = (
        json.loads(args.manifest.read_text(encoding="utf-8"))["targets"]
        if args.manifest
        else parse_panel_v2_targets(args.panel_v2_summary)
    )
    eligible = {
        tid for tid, meta in all_targets.items()
        if meta["split"] in ("dev", "held_out")
        and (args.split == "all" or meta["split"] == args.split)
        and (args.stratum is None or meta["ligand"]["torsion_stratum"] == args.stratum)
    }
    if args.targets is not None:
        wanted = {t.strip().lower() for t in args.targets.split(",") if t.strip()}
        if not wanted:
            parser.error("--targets requires at least one target ID")
        if unknown := wanted - all_targets.keys():
            parser.error(f"unknown target IDs: {', '.join(sorted(unknown))}")
        if mismatched := wanted - eligible:
            parser.error(
                f"target IDs outside the requested split ({args.split}) or torsion stratum "
                f"({args.stratum or 'any'}): {', '.join(sorted(mismatched))}"
            )
        eligible = wanted
    if not eligible:
        parser.error(f"no targets match split {args.split} and torsion stratum {args.stratum or 'any'}")
    target_ids = sorted(eligible)

    scoped: list[dict] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and args.out_jsonl.is_file():
        resumed: dict[tuple[str, str, int], dict] = {}
        for line_no, line in enumerate(args.out_jsonl.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            arm, tid, seed = row["arm"], row["target_id"], int(row["seed"])
            key = (arm, tid, seed)
            if arm not in arms or tid not in eligible or seed not in seeds:
                continue
            meta = all_targets[tid]
            expected = {"split": meta["split"], "torsion_stratum": meta["ligand"]["torsion_stratum"]}
            for field, value in expected.items():
                if row.get(field) != value:
                    parser.error(
                        f"{args.out_jsonl}:{line_no}: resumed target {tid} has {field}={row.get(field)!r}, "
                        f"expected {value!r} from the frozen panel"
                    )
            if key in resumed:
                if resumed[key] != row:
                    parser.error(f"{args.out_jsonl}:{line_no}: conflicting resumed rows for arm {arm}, target {tid}, seed {seed}")
                continue
            resumed[key] = row
            scoped.append(row)
            done.add(key)

    cases = {tid: ce.load_case(args.targets_dir.resolve() / tid) for tid in target_ids}
    syms = {tid: rdkit_symmetry_permutations(args.targets_dir.resolve() / tid, cases[tid][3], cases[tid][4]) for tid in target_ids}

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fd_bin = str(args.ferrumdock.resolve())
    with gpu_lock(not args.no_gpu_lock):
        with args.out_jsonl.open("a" if args.resume else "w", encoding="utf-8") as log_f:
            for seed in seeds:
                shift = seed % len(arms)
                rotated = arms[shift:] + arms[:shift]
                for arm in rotated:
                    for tid in target_ids:
                        if (arm, tid, seed) in done:
                            continue
                        rec = run_one(arm, tid, all_targets[tid], seed, args.targets_dir.resolve() / tid, fd_bin, syms[tid][0], syms[tid][1], cases[tid], args.timeout)
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        scoped.append(rec)
                        done.add((arm, tid, seed))

    agg = {
        "overall": {a: summarize_slice([r for r in scoped if r["arm"] == a]) for a in arms},
        "by_split": {
            a: {sp: summarize_slice([r for r in scoped if r["arm"] == a and r["split"] == sp])
                for sp in sorted({r["split"] for r in scoped if r["arm"] == a})}
            for a in arms
        },
        "by_stratum": {
            a: {st: summarize_slice([r for r in scoped if r["arm"] == a and r["torsion_stratum"] == st])
                for st in ("0-2", "3-6", "7-12", "13+")
                if any(r["arm"] == a and r["torsion_stratum"] == st for r in scoped)}
            for a in arms
        },
    }
    meta = {
        "n_targets": len(target_ids),
        "seeds": seeds,
        "arms": arms,
        "split": args.split,
        "stratum": args.stratum,
        "timeout_s": args.timeout,
        "total_records": len(scoped),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps({"metadata": meta, "summary": agg}, indent=2) + "\n", encoding="utf-8")
    args.summary_md.parent.mkdir(parents=True, exist_ok=True)
    args.summary_md.write_text(render_markdown(args.title, agg, arms, meta), encoding="utf-8")
    print(f"Wrote {len(scoped)} records -> {args.summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
