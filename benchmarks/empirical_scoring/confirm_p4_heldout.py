#!/usr/bin/env python3
"""Generate untouched Panel v2 held-out frozen bank (39 targets x 10 seeds)
and run ONE-TIME confirmatory P4 evaluation on:
  1. Panel v2 held-out (all-atom explicit-H & heavy-only virtual-H; all 39 + clean_strict 13)
  2. PB2 speed36 (all 139 + clean_strict 120)

Strict pre-label sealing: zero tuning or weight modification after evaluation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEEDS = list(range(42, 52))
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import frozen_cache as FC  # noqa: E402

DOCK_CONFIG = {
    "backend": "cpu", "search_strategy": "steric-cooperative-v1", "num_modes": 20,
    "search_evaluation_budget": 32768, "cpu_threads": 1,
}


def _load_pb():
    """The PoseBusters v2 runner; refuses a copy that cannot enforce reference-graph verification."""
    return FC.load_pb_runner(REPO)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261223
) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return (round(draws[int(0.025 * (n_draws - 1))], 2), round(draws[int(0.975 * (n_draws - 1))], 2))


def parse_pdbqt_models(path: Path) -> list[dict[int, tuple[float, float, float]]]:
    models = []
    cur = {}
    in_model = False
    for line in path.read_text().splitlines():
        if line.startswith("MODEL "):
            in_model = True
            cur = {}
        elif line.startswith("ENDMDL"):
            models.append(cur)
            in_model = False
        elif in_model and line.startswith(("ATOM  ", "HETATM")):
            serial = int(line[6:11])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            cur[serial] = (x, y, z)
    return models


def rmsd_direct(a: list[tuple[float, float, float]], b: list[tuple[float, float, float]]) -> float:
    s = 0.0
    for (x, y, z), (i, j, k) in zip(a, b, strict=True):
        s += (x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2
    return math.sqrt(s / len(a))


class DockFailed(RuntimeError):
    def __init__(self, returncode: int, elapsed: float, stderr: str, *, timed_out: bool = False):
        super().__init__(f"dock exit {returncode}")
        self.returncode = returncode
        self.elapsed = elapsed
        self.stderr = stderr
        self.timed_out = timed_out


def record_failure(staging: Path, out_dir: Path, expected: dict, failure: DockFailed) -> None:
    # A negative result is evidence, never a reusable pose bank. Keep each
    # attempt outside staging so cache cleanup cannot erase earlier failures.
    dest = Path(tempfile.mkdtemp(prefix=f'{out_dir.name}.failed-', dir=out_dir.parent))
    manifest = staging / 'manifest.json'
    status = 'timeout' if failure.timed_out else 'process_error'
    evidence = {}
    for path in (manifest, staging/'scores.tsv'):
        if path.is_file() and not path.is_symlink():
            target = dest/path.name
            target.write_bytes(path.read_bytes())
            evidence[path.name] = sha256_file(target)
    if 'manifest.json' in evidence and failure.returncode == 1:
        try:
            m = json.loads((dest/'manifest.json').read_bytes())
            if (m['schema_version'] == FC.DOCK_SCHEMA and m['status'] == 'no_valid_pose'
                    and m['exit_code'] == 1 and m['poses'] == [] and m['effort']['num_modes_written'] == 0
                    and m['configuration']['seed'] == expected['seed']
                    and m['configuration']['backend'] == expected['backend']
                    and m['build']['executable_sha256'] == expected['binary_sha256']
                    and all(m['inputs'][k]['fdmol_sha256'] == v for k, v in expected['input_sha256'].items())):
                status = 'no_valid_pose'
        except (KeyError, TypeError, ValueError):
            pass  # malformed diagnostics are process errors, not scientific misses
    FC.atomic_write_text(dest/'attempt.json', json.dumps(dict(request=expected, status=status,
        returncode=failure.returncode, wall_s=failure.elapsed, stderr=failure.stderr,
        artifacts=evidence), allow_nan=False) + '\n')


def dock_one(args: tuple) -> tuple[str, int, int, float]:
    """Dock one task into private staging; a run is reused only with a validated cache receipt."""
    fd_bin, target_dir, out_dir, tid, seed, binary_sha256 = args
    expected = dict(
        task_id=f"{tid}-{seed}", seed=seed, binary_sha256=binary_sha256, backend="cpu",
        configuration=dict(DOCK_CONFIG, optimizer='opt00', exhaustiveness=16, mc_steps_per_chain=2048),
        scoring='vina', max_poses=20,
        requested_box=json.loads((target_dir/'box.json').read_bytes()),
        pdbqt_sha256={role:sha256_file(target_dir/(role+'.pdbqt')) for role in ('ligand','receptor')},
        input_sha256={"receptor": sha256_file(target_dir / "receptor.fdmol"),
                      "ligand": sha256_file(target_dir / "ligand.fdmol")},
    )
    elapsed = [0.0]

    def produce(staging: Path) -> None:
        try:
            elapsed[0] = _run_dock(fd_bin, target_dir, staging, seed)
        except DockFailed as exc:
            record_failure(staging, out_dir, expected, exc)
            raise

    try:
        FC.stage_dock_run(out_dir, produce, **expected)
    except DockFailed as exc:  # includes exit 1 / no_valid_pose: never cached
        return (tid, seed, exc.returncode or 1, exc.elapsed)
    except FC.CacheError as exc:
        print(f"CACHE-REJECT {tid}-{seed}: {exc}", file=sys.stderr)
        return (tid, seed, 2, elapsed[0])
    return (tid, seed, 0, elapsed[0])


def _run_dock(fd_bin: Path, target_dir: Path, out_dir: Path, seed: int) -> float:
    cmd = [
        str(fd_bin),
        "dock",
        "--receptor", str(target_dir / "receptor.fdmol"),
        "--ligand", str(target_dir / "ligand.fdmol"),
        "--box-json", str(target_dir / "box.json"),
        "--backend", "cpu",
        "--scoring", "vina",
        "--policy-preset", "steric-cooperative-v1",
        "--search-evaluation-budget", "32768",
        "--num-modes", "20",
        "--cpu-threads", "1",
        "--seed", str(seed),
        "--overwrite",
        "--out-dir", str(out_dir),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
    except subprocess.TimeoutExpired as exc:
        raise DockFailed(124, time.perf_counter() - t0, str(exc), timed_out=True) from exc
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise DockFailed(proc.returncode, dt, proc.stderr)
    return dt


def eval_arm_set(arms: dict[str, dict[str, float]], weights_p4: dict[str, float]) -> dict[str, dict[str, float]]:
    out = dict(arms)
    out["P4_rank_v2_fitted"] = weights_p4
    return out


def summarize_table(
    label: str,
    arms: dict[str, dict[str, float]],
    pools: list[dict],
    target_subset: set[str] | None = None,
    seed: int = 20261223,
) -> list[dict]:
    sub = [p for p in pools if target_subset is None or p["target"] in target_subset]
    n_p = len(sub)
    arm_pt = {}
    arm_hits = {}
    arm_mrr = {}
    arm_t3 = {}
    arm_t9 = {}
    arm_t20 = {}
    for arm_name, w in arms.items():
        pt = {}
        t1 = t3 = t9 = t20 = 0
        mrr = 0.0
        for p in sub:
            if arm_name == "A00_published":
                order = list(range(len(p["hits"])))
            else:
                order = sorted(range(len(p["hits"])), key=lambda i: sum(val * p["rows"][i][k] for k, val in w.items()))
            first = 0
            for rk, i in enumerate(order, 1):
                if p["hits"][i]:
                    first = rk
                    break
            if 0 < first <= 1:
                t1 += 1
            if 0 < first <= 3:
                t3 += 1
            if 0 < first <= 9:
                t9 += 1
            if 0 < first <= 20:
                t20 += 1
            if first > 0:
                mrr += 1.0 / first
            pt.setdefault(p["target"], []).append(1 if first == 1 else 0)
        arm_pt[arm_name] = pt
        arm_hits[arm_name] = t1
        arm_t3[arm_name] = t3
        arm_t9[arm_name] = t9
        arm_t20[arm_name] = t20
        arm_mrr[arm_name] = mrr / n_p if n_p else 0.0

    rows = []
    print(f"\n=== {label} (attempts={n_p}, targets={len({p['target'] for p in sub})}) ===")
    print(f"{'Arm':22s} | {'T1':>4s} {'%':>6s} | {'T3':>3s} {'T9':>3s} {'T20':>3s} | {'MRR':>6s} | {'vs A00 (G/L, d pp, CI95)':>28s} | {'vs A03 (G/L, d pp, CI95)':>28s}")
    print("-" * 118)
    for arm_name in arms:
        vs = {}
        for ref_name in ("A00_published", "A03_vina_sum"):
            g = l = 0
            per_t = []
            for t in sorted(arm_pt[arm_name]):
                dl = [a - b for a, b in zip(arm_pt[arm_name][t], arm_pt[ref_name][t])]
                g += sum(1 for x in dl if x == 1)
                l += sum(1 for x in dl if x == -1)
                per_t.append((sum(dl), len(dl)))
            ci = bootstrap_ci_pp(per_t, n_draws=10000, seed=seed)
            vs[ref_name] = {"gains": g, "losses": l, "net": g - l, "delta_pp": round(100.0 * (g - l) / n_p, 2), "ci95_pp": list(ci)}
        rec = {
            "arm": arm_name,
            "top1": arm_hits[arm_name],
            "top1_pct": round(100.0 * arm_hits[arm_name] / n_p, 2),
            "top3": arm_t3[arm_name],
            "top9": arm_t9[arm_name],
            "top20": arm_t20[arm_name],
            "mrr": round(arm_mrr[arm_name], 4),
            "vs_published": vs["A00_published"],
            "vs_vina_sum": vs["A03_vina_sum"],
        }
        rows.append(rec)
        vp = vs["A00_published"]
        va = vs["A03_vina_sum"]
        print(
            f"{arm_name:22s} | {rec['top1']:4d} {rec['top1_pct']:6.2f} | {rec['top3']:3d} {rec['top9']:3d} {rec['top20']:3d} | "
            f"{rec['mrr']:6.4f} | "
            f"{vp['gains']:3d}/{vp['losses']:<3d} {vp['delta_pp']:+6.2f} [{vp['ci95_pp'][0]:+5.2f},{vp['ci95_pp'][1]:+5.2f}] | "
            f"{va['gains']:3d}/{va['losses']:<3d} {va['delta_pp']:+6.2f} [{va['ci95_pp'][0]:+5.2f},{va['ci95_pp'][1]:+5.2f}]"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd-bin", type=Path, default=REPO / "data/local/adv_scoring_baseline/ferrumdock-baseline")
    parser.add_argument("--scorer-bin", type=Path, default=REPO / "target/release/examples/empirical_rerank_pool")
    parser.add_argument("--panel-manifest", type=Path, default=REPO / "benchmarks/panel_v2/manifest.json")
    parser.add_argument("--targets-dir", type=Path, default=REPO / "data/local/panel_v2/targets")
    parser.add_argument("--work-dir", type=Path, default=REPO / "data/local/adv_scoring_p4_heldout")
    parser.add_argument("--artifact-json", type=Path, default=REPO / "benchmarks/results/empirical_rerank_p4_2026-12-23/artifact_manifest.json")
    parser.add_argument("--leakage-json", type=Path, default=REPO / "benchmarks/results/empirical_rerank_p4_2026-12-23/leakage_audit.json")
    parser.add_argument("--pb2-features", type=Path, default=REPO / "data/local/adv_scoring_p3/pb2_features.tsv")
    parser.add_argument("--pb2-manifest", type=Path, default=REPO / "data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json")
    parser.add_argument("--pb2-full", type=Path, default=REPO / "data/local/speed36/full")
    parser.add_argument("--out-json", type=Path, default=REPO / "benchmarks/results/empirical_rerank_p4_2026-12-23/heldout_summary.json")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    manifest = json.loads(args.panel_manifest.read_text())
    held_targets = sorted(k for k, v in manifest["targets"].items() if v["split"] == "held_out")
    assert len(held_targets) == 39, f"expected 39 held_out targets, got {len(held_targets)}"

    artifact = json.loads(args.artifact_json.read_text())
    p4_weights = artifact["weights"]
    leakage = json.loads(args.leakage_json.read_text())
    held_clean_strict = set(leakage["dev_vs_held_out"]["clean_strict_ids"])
    held_clean_ps = set(leakage["dev_vs_held_out"]["clean_no_pdb_or_smiles_ids"])
    pb2_clean_strict = set(leakage["dev_vs_pb2"]["clean_strict_ids"])

    # Pin prepared geometry, molecule identity and evaluation references before dispatch.
    for t in held_targets:
        for name,item in manifest['targets'][t]['files'].items():
            if sha256_file(args.targets_dir/t/name)!=item['sha256']:
                raise ValueError(f'input drift for {t}/{name}')
    # Step 1: Run 390 previously studied held-out docking attempts
    fd_bin_sha = sha256_file(args.fd_bin)
    scorer_bin_sha = sha256_file(args.scorer_bin)
    jobs = [
        (args.fd_bin, args.targets_dir / t, args.work_dir / "runs" / f"{t}-{s}", t, s, fd_bin_sha)
        for t in held_targets
        for s in SEEDS
    ]
    t0 = time.perf_counter()
    failures = 0
    times = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tid, seed, rc, dt in ex.map(dock_one, jobs):
            if rc != 0:
                failures += 1
                print(f"FAIL {tid}-{seed} rc={rc}", file=sys.stderr)
            elif dt > 0:
                times.append(dt)
    dock_elapsed = time.perf_counter() - t0
    print(f"[HELDOUT DOCK] jobs={len(jobs)} failures={failures} wall={dock_elapsed:.1f}s med_job={statistics.median(times) if times else 0:.2f}s", flush=True)
    if failures > 0:
        raise RuntimeError(f"{failures} held-out dock jobs failed")
    if sha256_file(args.fd_bin) != fd_bin_sha:
        raise RuntimeError("dock binary changed during run")

    # Step 2: Score held-out Top-20 pools with BOTH all-atom (explicit H) and heavy-only (virtual H)
    arms = {
        "A00_published": {},
        "A01_vina_inter": {"vina_inter": 1.0},
        "A03_vina_sum": {"vina_inter": 1.0, "vina_intra": 1.0},
        "B01_vina_hbond": {"vina_inter": 1.0, "vina_intra": 1.0, "hbond": 0.6},
        "B03_vina_ionic": {"vina_inter": 1.0, "vina_intra": 1.0, "ionic_attract": 0.6, "ionic_repulse": 0.4},
        "B06_vina_hydro": {"vina_inter": 1.0, "vina_intra": 1.0, "hydrophobic_sat": 0.15},
        "B08_vina_halogen": {"vina_inter": 1.0, "vina_intra": 1.0, "halogen_bond": 0.3},
        "C05_unfitted": {
            "vina_inter": 1.0, "vina_intra": 1.0, "hbond": 0.6, "pi_parallel": 0.5,
            "pi_tshaped": 0.35, "cation_pi": 0.5, "ionic_attract": 0.6, "ionic_repulse": 0.4,
            "hydrophobic_sat": 0.15, "torsion_strain": 0.25, "buried_polar": 0.15, "halogen_bond": 0.3,
        },
        "P4_rank_v2_fitted": p4_weights,
    }

    held_results = {}
    for coord_mode in ("all-atom", "heavy-only"):
        pools = []
        feat_out = args.work_dir / f"heldout_features_{coord_mode}.tsv"
        feat_stage = feat_out.with_name(f".{feat_out.name}.staging-{os.getpid()}")
        with feat_stage.open("w", newline="") as ff:
            writer = None
            for t in held_targets:
                tdir = args.targets_dir / t
                box = json.loads((tdir / "box.json").read_bytes())
                lig_ref = parse_pdbqt_models(tdir / "ligand.pdbqt")
                # ligand.pdbqt has no MODEL wrapper; parse directly
                ref_all = {}
                heavy_serials = []
                all_serials = []
                for line in (tdir / "ligand.pdbqt").read_text().splitlines():
                    if line.startswith(("ATOM  ", "HETATM")):
                        s_id = int(line[6:11])
                        at_type = line[77:79].strip()
                        all_serials.append(s_id)
                        ref_all[s_id] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                        if at_type not in ("H", "HD"):
                            heavy_serials.append(s_id)
                use_serials = all_serials if coord_mode == "all-atom" else heavy_serials

                rows_in = []
                pose_meta = {}
                for seed in SEEDS:
                    models = parse_pdbqt_models(args.work_dir / "runs" / f"{t}-{seed}" / "poses.pdbqt")
                    pose_meta[seed] = models
                    for rk, m in enumerate(models, 1):
                        cid = seed * 100 + rk
                        xyz = " ".join(f"{sid} {m[sid][0]} {m[sid][1]} {m[sid][2]}" for sid in use_serials)
                        rows_in.append(f"{seed} {cid} {xyz}")

                cmd = [str(args.scorer_bin), str(tdir), *map(str, box["center"] + box["size"]), coord_mode]
                proc = subprocess.run(cmd, input="\n".join(rows_in) + "\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=120)
                lines = proc.stdout.splitlines()
                header = lines[0].split("\t")
                if writer is None:
                    writer = csv.writer(ff, delimiter="\t", lineterminator="\n")
                    writer.writerow(["target", "orig_rank", *header])
                scored = {}
                for line in lines[1:]:
                    rec = dict(zip(header, line.split("\t"), strict=True))
                    scored[int(rec["seed"]), int(rec["cid"])] = {k: float(v) for k, v in rec.items() if k not in ("seed", "cid")}

                # Label ONLY after all scores for this target are computed
                ref_heavy_xyz = [ref_all[sid] for sid in heavy_serials]
                for seed in SEEDS:
                    models = pose_meta[seed]
                    p_rows = []
                    p_hits = []
                    for rk, m in enumerate(models, 1):
                        cid = seed * 100 + rk
                        p_rows.append(scored[seed, cid])
                        pose_h = [m[sid] for sid in heavy_serials]
                        p_hits.append(1 if rmsd_direct(pose_h, ref_heavy_xyz) <= 2.0 else 0)
                        writer.writerow([t, rk, seed, cid, *(scored[seed, cid][h] for h in header[2:])])
                    pools.append({"target": t, "seed": seed, "rows": p_rows, "hits": p_hits})

        FC.write_feature_table(
            feat_out, feat_stage,
            FC.feature_identity(kind="panel_v2_heldout", coord_mode=coord_mode, saturation=True,
                                scorer_binary_sha256=scorer_bin_sha, seeds=SEEDS, targets=held_targets,
                                header=FC.HELDOUT_HEADER),
        )
        held_results[f"heldout_{coord_mode}_all39"] = summarize_table(f"Panel v2 Held-Out ({coord_mode}, ALL 39)", arms, pools)
        held_results[f"heldout_{coord_mode}_clean_no_pdb_smi"] = summarize_table(f"Panel v2 Held-Out ({coord_mode}, no PDB/SMILES)", arms, pools, held_clean_ps)
        held_results[f"heldout_{coord_mode}_clean_strict"] = summarize_table(f"Panel v2 Held-Out ({coord_mode}, CLEAN STRICT)", arms, pools, held_clean_strict)

    # Step 3: Zero-shot evaluation of locked P4 weights on PB2 speed36 (all 139 + clean_strict 120)
    import numpy as np
    pb = _load_pb()

    pb_raw = json.loads(args.pb2_manifest.read_text())["targets"]
    pb_targets = {t["target_id"]: t for t in pb_raw if t["prep_status"] == "prepared"}
    pb_records = [json.loads(l) for l in (args.pb2_full / "fd.jsonl").read_text().splitlines()]
    pb_lookup = {(r["target_id"], r["seed"]): r for r in pb_records}

    pb2_identity = FC.feature_identity(
        kind="pb2_speed36", coord_mode="all-atom", saturation=True, scorer_binary_sha256=scorer_bin_sha,
        seeds=range(42, 47), targets=list(pb_targets), header=FC.FEATURE_HEADER)
    feat_map = {}
    for row in FC.load_feature_table(args.pb2_features, pb2_identity):
        feat_map[(row["target"], int(row["seed"]), int(row["cid"]))] = {k: float(v) for k, v in row.items() if k not in ("target", "seed", "cid")}

    pb_pools = []
    for tid, t in sorted(pb_targets.items()):
        d = Path(t["target_dir"])
        _, heavy, ref, _ = FC.verified_geometry(pb, d)
        perms, method = pb.rep.rdkit_symmetry_permutations(d, heavy, ref)
        ref_xyz = np.array([ref[s] for s in heavy])
        perms_arr = np.asarray(perms)
        for seed in range(42, 47):
            r = pb_lookup[tid, seed]
            poses = pb.ce.parse_poses(args.pb2_full / "fd" / f"{tid}-42" / "out/tasks" / f"{tid}-{seed}" / "poses.pdbqt")
            p_rows, p_hits = [], []
            for rk, ((atoms, _), check) in enumerate(zip(poses, r["pb_pose_checks"], strict=True), 1):
                cid = seed * 100 + rk
                p_rows.append(feat_map[(tid, seed, cid)])
                xyz = np.array([atoms[s][1] for s in heavy])
                sq = ((xyz[perms_arr] - ref_xyz) ** 2).sum(axis=2).mean(axis=1).min()
                p_hits.append(1 if (sq <= 4.0 and check["pb_valid"]) else 0)
            pb_pools.append({"target": tid, "seed": seed, "rows": p_rows, "hits": p_hits})

    pb_results = {
        "pb2_all139": summarize_table("PB2 speed36 Zero-Shot (Explicit H, ALL 139)", arms, pb_pools, seed=20240601),
        "pb2_clean_strict120": summarize_table("PB2 speed36 Zero-Shot (Explicit H, CLEAN STRICT 120)", arms, pb_pools, pb2_clean_strict, seed=20240601),
    }

    payload = {
        "schema": "fd-p4-heldout-confirmation-v1",
        "artifact_manifest_sha256": sha256_file(args.artifact_json),
        "weights_p4": p4_weights,
        "heldout_dock_failures": failures,
        "heldout_dock_wall_s": round(dock_elapsed, 2),
        "heldout": held_results,
        "pb2_zero_shot": pb_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    FC.atomic_write_text(args.out_json, json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
