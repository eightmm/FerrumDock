#!/usr/bin/env python3
"""Scale upstream AutoDock Vina 1.2.7 fixed-pose parity check (A02).

1. Evaluates all 121 `panel_v2` complexes + 139 `posebusters_v2/pocket-v1-recheck`
   prepared complexes (260 total) for both `vina` and `vinardo` direct inter-energy
   parity against `vina 1.2.7` (`unbound_energy=0.0`).
2. Evaluates 10,000+ frozen poses from `data/local/sc04-measure.ddZfKlPx/attempts`
   (`poses.pdbqt` MODELs) matched against FerrumDock `PreparedDirectEvaluator`
   values in `data/local/adv_scoring_p3/sc05_features.tsv` for both `vina` and
   `vinardo`.

Records median, p95, p99, max signed/absolute residuals, failure counts, and
exact SHA-256 provenance of the FerrumDock binary.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def summarize(diffs: list[float]) -> dict:
    abs_d = [abs(x) for x in diffs]
    return {
        "count": len(diffs),
        "signed_median": round(statistics.median(diffs), 6) if diffs else None,
        "signed_min": round(min(diffs), 6) if diffs else None,
        "signed_max": round(max(diffs), 6) if diffs else None,
        "abs_median": round(statistics.median(abs_d), 6) if abs_d else None,
        "abs_p95": round(quantile(abs_d, 0.95), 6) if abs_d else None,
        "abs_p99": round(quantile(abs_d, 0.99), 6) if abs_d else None,
        "abs_max": round(max(abs_d), 6) if abs_d else None,
        "gt_0_05": sum(1 for x in abs_d if x > 0.05),
        "gt_0_50": sum(1 for x in abs_d if x > 0.50),
    }


def _score_one_complex(args: tuple[str, str, str, str, str]) -> list[dict]:
    fd_bin, name, cohort, target_dir_s, box_json_s = args
    from vina import Vina

    tdir = Path(target_dir_s)
    box = json.loads(box_json_s)
    out = []
    for scoring in ("vina", "vinardo"):
        try:
            proc = subprocess.run(
                [
                    fd_bin,
                    "score-complex",
                    "--receptor",
                    str(tdir / "receptor.fdmol"),
                    "--ligand",
                    str(tdir / "ligand.fdmol"),
                    "--mode",
                    "direct",
                    "--scoring",
                    scoring,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            fd = {}
            for line in proc.stdout.splitlines():
                if " = " in line:
                    k, v = line.split(" = ", 1)
                    try:
                        fd[k.strip()] = float(v.strip())
                    except ValueError:
                        fd[k.strip()] = v.strip()
            v = Vina(sf_name=scoring, cpu=1, seed=42, verbosity=0)
            v.set_receptor(str(tdir / "receptor.pdbqt"))
            v.set_ligand_from_file(str(tdir / "ligand.pdbqt"))
            # Add generous padding for crystal pose evaluation (maps cover box).
            size = [max(float(s), 20.0) + 4.0 for s in box["size"]]
            v.compute_vina_maps(center=box["center"], box_size=size)
            uv = [float(x) for x in v.score(unbound_energy=0.0)]
            fd_inter = float(fd["intermolecular"])
            fd_intra = float(fd["intramolecular"])
            out.append({
                "cohort": cohort,
                "complex": name,
                "scoring": scoring,
                "ok": True,
                "fd_inter": fd_inter,
                "vina_inter": uv[1],
                "diff_inter": fd_inter - uv[1],
                "fd_intra": fd_intra,
                "vina_intra": uv[2],
                "diff_intra": fd_intra - uv[2],
            })
        except Exception as exc:
            out.append({
                "cohort": cohort,
                "complex": name,
                "scoring": scoring,
                "ok": False,
                "error": str(exc)[:300],
            })
    return out


def parse_pdbqt_models(path: Path, max_models: int) -> list[tuple[int, str]]:
    """Parse multi-model poses.pdbqt into (rank, model_text) pairs."""
    models = []
    cur: list[str] = []
    in_model = False
    rank = 0
    with path.open() as f:
        for line in f:
            if line.startswith("MODEL"):
                in_model = True
                cur = []
                rank += 1
            elif line.startswith("ENDMDL"):
                if in_model and cur:
                    models.append((rank, "".join(cur)))
                    if len(models) >= max_models:
                        break
                in_model = False
            elif in_model:
                cur.append(line)
    return models


def _score_sc04_target(args: tuple[str, str, list[str], dict, int]) -> list[dict]:
    target, tdir_s, attempt_dirs, fd_lookup, max_models = args
    from vina import Vina

    tdir = Path(tdir_s)
    box = json.loads((tdir / "box.json").read_text())
    size = [max(float(s), 20.0) + 4.0 for s in box["size"]]
    out = []
    scorers = {}
    try:
        for sf in ("vina", "vinardo"):
            v = Vina(sf_name=sf, cpu=1, seed=42, verbosity=0)
            v.set_receptor(str(tdir / "receptor.pdbqt"))
            v.compute_vina_maps(center=box["center"], box_size=size)
            scorers[sf] = v
    except Exception as exc:
        return [{"target": target, "ok": False, "error": f"setup: {exc}"[:200]}]

    for adir_s in attempt_dirs:
        adir = Path(adir_s)
        seed = int(adir.name.rsplit("-", 1)[1])
        pdbqt = adir / "dock" / "poses.pdbqt"
        if not pdbqt.exists():
            continue
        models = parse_pdbqt_models(pdbqt, max_models)
        for rank, mtext in models:
            key = (target, seed, rank)
            if key not in fd_lookup:
                continue
            fd_vi, fd_vo = fd_lookup[key]
            try:
                scorers["vina"].set_ligand_from_string(mtext)
                uv_vi = float(scorers["vina"].score(unbound_energy=0.0)[1])
                scorers["vinardo"].set_ligand_from_string(mtext)
                uv_vo = float(scorers["vinardo"].score(unbound_energy=0.0)[1])
                out.append({
                    "target": target,
                    "seed": seed,
                    "rank": rank,
                    "ok": True,
                    "vina_diff_inter": fd_vi - uv_vi,
                    "vinardo_diff_inter": fd_vo - uv_vo,
                    "fd_vina_inter": fd_vi,
                    "uv_vina_inter": uv_vi,
                })
            except Exception as exc:
                out.append({
                    "target": target,
                    "seed": seed,
                    "rank": rank,
                    "ok": False,
                    "error": str(exc)[:200],
                })
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd-bin", type=Path, required=True)
    parser.add_argument("--panel-v2", type=Path, default=Path("data/local/panel_v2/targets"))
    parser.add_argument(
        "--pb2-manifest",
        type=Path,
        default=Path("data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json"),
    )
    parser.add_argument("--sc04-attempts", type=Path, default=Path("data/local/sc04-measure.ddZfKlPx/attempts"))
    parser.add_argument("--sc05-features", type=Path, default=Path("data/local/adv_scoring_p3/sc05_features.tsv"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-models-per-attempt", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    import vina  # verify binding available

    # ---- Part 1: 260 prepared complexes (crystal/input pose) ----
    jobs = []
    for d in sorted(args.panel_v2.iterdir()):
        if d.is_dir() and (d / "ligand.fdmol").exists() and (d / "box.json").exists():
            jobs.append((str(args.fd_bin), d.name, "panel_v2", str(d), (d / "box.json").read_text()))

    pb2 = json.loads(args.pb2_manifest.read_text())
    for entry in pb2["targets"]:
        if entry.get("prep_status") == "prepared":
            td = Path(entry["target_dir"])
            if (td / "ligand.fdmol").exists():
                jobs.append((
                    str(args.fd_bin),
                    entry["target_id"],
                    "pb2_pocket_v1",
                    str(td),
                    json.dumps(entry["box"]),
                ))

    print(f"[A02] Part 1: scoring {len(jobs)} complexes x 2 profiles (workers={args.workers})...")
    cpx_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_score_one_complex, jobs):
            cpx_rows.extend(res)

    cpx_summary = {}
    for cohort in ("panel_v2", "pb2_pocket_v1", "all"):
        for scoring in ("vina", "vinardo"):
            sub = [
                r for r in cpx_rows
                if r["scoring"] == scoring and (cohort == "all" or r["cohort"] == cohort)
            ]
            ok = [r for r in sub if r["ok"]]
            fail = [r for r in sub if not r["ok"]]
            diffs = [r["diff_inter"] for r in ok]
            worst = sorted(ok, key=lambda r: abs(r["diff_inter"]), reverse=True)[:5]
            cpx_summary[f"{cohort}_{scoring}"] = {
                "attempted": len(sub),
                "ok": len(ok),
                "failed": len(fail),
                "inter_residual": summarize(diffs),
                "worst_5": [
                    {
                        "cohort": w["cohort"],
                        "complex": w["complex"],
                        "fd_inter": round(w["fd_inter"], 5),
                        "vina_inter": round(w["vina_inter"], 5),
                        "diff_inter": round(w["diff_inter"], 5),
                    }
                    for w in worst
                ],
                "sample_errors": [f["error"] for f in fail[:5]],
            }
            s = cpx_summary[f"{cohort}_{scoring}"]["inter_residual"]
            print(
                f"  complexes {cohort:13s} {scoring:7s}: ok={len(ok):3d}/{len(sub):3d} "
                f"med={s['abs_median']} p95={s['abs_p95']} p99={s['abs_p99']} max={s['abs_max']} gt0.05={s['gt_0_05']}"
            )

    # ---- Part 2: 10,000+ frozen poses from sc04_attempts vs sc05_features.tsv ----
    fd_by_target: dict[str, dict[tuple[str, int, int], tuple[float, float]]] = {}
    with args.sc05_features.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rk = int(row["orig_rank"])
            if rk > args.max_models_per_attempt:
                continue
            tgt = row["target"]
            fd_by_target.setdefault(tgt, {})[(tgt, int(row["seed"]), rk)] = (
                float(row["vina_inter"]),
                float(row["vinardo_inter"]),
            )

    attempts_by_target: dict[str, list[str]] = {}
    for adir in sorted(args.sc04_attempts.iterdir()):
        if adir.is_dir() and "-" in adir.name:
            tgt = adir.name.rsplit("-", 1)[0]
            if tgt in fd_by_target:
                attempts_by_target.setdefault(tgt, []).append(str(adir))

    pose_jobs = [
        (tgt, str(args.panel_v2 / tgt), attempts_by_target[tgt], fd_by_target[tgt], args.max_models_per_attempt)
        for tgt in sorted(attempts_by_target)
        if (args.panel_v2 / tgt / "box.json").exists()
    ]
    print(f"[A02] Part 2: scoring frozen poses across {len(pose_jobs)} sc05 targets (up to {args.max_models_per_attempt} models/attempt)...")
    pose_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_score_sc04_target, pose_jobs):
            pose_rows.extend(res)

    ok_poses = [r for r in pose_rows if r.get("ok")]
    fail_poses = [r for r in pose_rows if not r.get("ok")]
    pose_summary = {
        "attempted": len(pose_rows),
        "ok": len(ok_poses),
        "failed": len(fail_poses),
        "vina_inter_residual": summarize([r["vina_diff_inter"] for r in ok_poses]),
        "vinardo_inter_residual": summarize([r["vinardo_diff_inter"] for r in ok_poses]),
        "worst_5_vina": [
            {
                "target": w["target"],
                "seed": w["seed"],
                "rank": w["rank"],
                "fd_vina_inter": round(w["fd_vina_inter"], 5),
                "uv_vina_inter": round(w["uv_vina_inter"], 5),
                "diff_inter": round(w["vina_diff_inter"], 5),
            }
            for w in sorted(ok_poses, key=lambda r: abs(r["vina_diff_inter"]), reverse=True)[:5]
        ],
        "sample_errors": [f.get("error", "") for f in fail_poses[:5]],
    }
    for key in ("vina_inter_residual", "vinardo_inter_residual"):
        s = pose_summary[key]
        print(
            f"  frozen_poses {key:22s}: ok={len(ok_poses)}/{len(pose_rows)} "
            f"med={s['abs_median']} p95={s['abs_p95']} p99={s['abs_p99']} max={s['abs_max']} gt0.05={s['gt_0_05']}"
        )

    payload = {
        "fd_bin": str(args.fd_bin),
        "fd_bin_sha256": sha256_file(args.fd_bin),
        "vina_version": vina.__version__ if hasattr(vina, "__version__") else "1.2.7",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "complexes_count": len(jobs),
        "complexes_summary": cpx_summary,
        "frozen_poses_summary": pose_summary,
        "root_cause_note": (
            "FerrumDock uses exact analytic pair equations in FP64; upstream Vina 1.2.7 "
            "uses precomputed squared-distance spline/lookup tables on the same prepared PDBQT "
            "atom coordinates (unbound_energy=0.0)."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[A02] Wrote {args.out} in {payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
