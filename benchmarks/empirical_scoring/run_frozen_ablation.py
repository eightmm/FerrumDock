#!/usr/bin/env python3
"""P3 controlled frozen-candidate reranking ablation driver.

Reuses existing archive loaders without duplicating validation logic:
  - `sc05`: PR #373 cooperative CPU bank (82 targets x 10 seeds = 820 attempts,
    heavy-only coordinates with `HydrogenGeometryMode::DeterministicVirtual`).
  - `pb2`:  Speed36 PoseBusters v2 bank (139 targets x 5 seeds = 695 trials,
    all-atom coordinates with explicit `HD`).

Strict pre-label sealing: all scores, raw features, and rankings are computed
and hashed BEFORE reading crystal reference coordinates. Exact ties keep the
original published candidate order.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import frozen_cache as FC  # noqa: E402


def _load_pb():
    """The PoseBusters v2 runner; refuses a copy that cannot enforce reference-graph verification."""
    return FC.load_pb_runner(REPO)

RAW_COLS = (
    "vina_inter",
    "vina_intra",
    "vinardo_inter",
    "vinardo_intra",
    "hbond",
    "pi_parallel",
    "pi_tshaped",
    "cation_pi",
    "ionic_attract",
    "ionic_repulse",
    "hydrophobic_sat",
    "torsion_strain",
    "electrostatic",
    "vdw",
    "buried_polar",
    "halogen_bond",
)

# Controlled ablation profiles (unfitted biophysical trial weights; NO tuning).
# Lower score is better for every arm.
def build_arms() -> dict[str, dict[str, float]]:
    c05 = {
        "vina_inter": 1.0,
        "vina_intra": 1.0,
        "hbond": 0.6,
        "pi_parallel": 0.5,
        "pi_tshaped": 0.35,
        "cation_pi": 0.5,
        "ionic_attract": 0.6,
        "ionic_repulse": 0.4,
        "hydrophobic_sat": 0.15,
        "torsion_strain": 0.25,
        "buried_polar": 0.15,
        "halogen_bond": 0.3,
    }
    arms: dict[str, dict[str, float]] = {
        "A00_published": {},  # sentinel: keeps original order
        "A01_vina_inter": {"vina_inter": 1.0},
        "A02_vinardo_inter": {"vinardo_inter": 1.0},
        "A03_vina_sum": {"vina_inter": 1.0, "vina_intra": 1.0},
        "A04_vinardo_sum": {"vinardo_inter": 1.0, "vinardo_intra": 1.0},
        # Single-term additions onto Vina sum (A03)
        "B01_vina_hbond": {"vina_inter": 1.0, "vina_intra": 1.0, "hbond": 0.6},
        "B02_vina_aromatic": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "pi_parallel": 0.5,
            "pi_tshaped": 0.35,
            "cation_pi": 0.5,
        },
        "B03_vina_ionic": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "ionic_attract": 0.6,
            "ionic_repulse": 0.4,
        },
        "B04_vina_torsion": {"vina_inter": 1.0, "vina_intra": 1.0, "torsion_strain": 0.25},
        "B05_vina_elec": {"vina_inter": 1.0, "vina_intra": 1.0, "electrostatic": 0.25},
        "B06_vina_hydro": {"vina_inter": 1.0, "vina_intra": 1.0, "hydrophobic_sat": 0.15},
        "B07_vina_buried": {"vina_inter": 1.0, "vina_intra": 1.0, "buried_polar": 0.15},
        "B08_vina_halogen": {"vina_inter": 1.0, "vina_intra": 1.0, "halogen_bond": 0.3},
        # Single-term additions onto Vina inter only (A01) for comparison
        "B09_vinai_hbond": {"vina_inter": 1.0, "hbond": 0.6},
        # Cumulative build-up
        "C01_hb_aro": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "hbond": 0.6,
            "pi_parallel": 0.5,
            "pi_tshaped": 0.35,
            "cation_pi": 0.5,
        },
        "C02_c01_ionic": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "hbond": 0.6,
            "pi_parallel": 0.5,
            "pi_tshaped": 0.35,
            "cation_pi": 0.5,
            "ionic_attract": 0.6,
            "ionic_repulse": 0.4,
        },
        "C03_c02_torsion": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "hbond": 0.6,
            "pi_parallel": 0.5,
            "pi_tshaped": 0.35,
            "cation_pi": 0.5,
            "ionic_attract": 0.6,
            "ionic_repulse": 0.4,
            "torsion_strain": 0.25,
        },
        "C04_c03_elec": {
            "vina_inter": 1.0,
            "vina_intra": 1.0,
            "hbond": 0.6,
            "pi_parallel": 0.5,
            "pi_tshaped": 0.35,
            "cation_pi": 0.5,
            "ionic_attract": 0.6,
            "ionic_repulse": 0.4,
            "torsion_strain": 0.25,
            "electrostatic": 0.25,
        },
        "C05_full_emp_v1": dict(c05),
        # Vina-free empirical profile (D01)
        "D01_pure_emp_v1": {
            "hbond": 1.2,
            "pi_parallel": 0.8,
            "pi_tshaped": 0.5,
            "cation_pi": 0.9,
            "ionic_attract": 1.0,
            "ionic_repulse": 0.6,
            "hydrophobic_sat": 0.45,
            "torsion_strain": 0.3,
            "electrostatic": 0.5,
            "vdw": 0.35,
            "buried_polar": 0.25,
            "halogen_bond": 0.4,
        },
    }
    # Leave-one-term-out from C05 (D04)
    for drop_name, drop_keys in (
        ("D04_loto_no_hbond", ("hbond",)),
        ("D04_loto_no_aromatic", ("pi_parallel", "pi_tshaped", "cation_pi")),
        ("D04_loto_no_ionic", ("ionic_attract", "ionic_repulse")),
        ("D04_loto_no_hydro", ("hydrophobic_sat",)),
        ("D04_loto_no_torsion", ("torsion_strain",)),
        ("D04_loto_no_buried", ("buried_polar",)),
        ("D04_loto_no_halogen", ("halogen_bond",)),
    ):
        d = dict(c05)
        for k in drop_keys:
            d.pop(k, None)
        arms[drop_name] = d
    return arms


def linear_score(row: dict[str, float], weights: dict[str, float]) -> float:
    return sum(w * row[k] for k, w in weights.items())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261216
) -> tuple[float, float]:
    """Target-cluster percentile bootstrap 95% CI in percentage points."""
    import random

    rng = random.Random(seed)
    k = len(per_target_deltas)
    # Precompute target mean delta
    means = [d / n for d, n in per_target_deltas]
    total_draws = []
    for _ in range(n_draws):
        s = 0.0
        for _ in range(k):
            s += means[rng.randrange(k)]
        total_draws.append(100.0 * s / k)
    total_draws.sort()
    lo = total_draws[int(0.025 * (n_draws - 1))]
    hi = total_draws[int(0.975 * (n_draws - 1))]
    return (round(lo, 2), round(hi, 2))


SC05_RUNS = REPO / 'data/local/sc04-measure.ddZfKlPx/attempts'
SC05_SEARCH_SHA = '1d9af5a30718bd5e535fc63728f50f5e7a8e8d36a150578473545e8636f1f4a5'


def sc05_archive():
    # Reuse the existing PR #373 archive loader verbatim.
    orig_path = sys.path[:]
    try:
        archive = SimpleNamespace(
            **runpy.run_path(
                str(REPO / "benchmarks/results/steric_colony_cpu_2026-12-16/analyze.py")
            )
        )
    finally:
        sys.path[:] = orig_path

    cohort = archive.cases()
    pins = {key: (r["bank_sha256"], int(r["published"])) for key, r in cohort.items()}
    cfg = SimpleNamespace(
        fd_backend="cpu",
        fd_chains=16,
        fd_steps=2048,
        fd_local_evals=128,
        modes=50,
        fd_steric_comparison_cap=32768,
    )
    return archive, cohort, pins, cfg


def sc05_bank(source, cfg, pins, runs, directory, target, seed):
    run = runs / f'{target}-{seed}'
    rc = json.loads((run / 'receipt.json').read_bytes())['exit_code']
    source.require(type(rc) is int and rc == 0, f'missing run {target}-{seed}')
    bank = source.selection.read_selection(run, directory / 'ligand.pdbqt', int(seed), cfg, exit_code=rc)
    manifest = (run / 'dock/manifest.json').read_bytes()
    source.require(hashlib.sha256(manifest).hexdigest() == bank.manifest_sha256 and
                   json.loads(manifest)['build']['executable_sha256'] == SC05_SEARCH_SHA,
                   'different search executable')
    source.require((source.bank_digest(bank), len(bank.published)) == pins[target, str(seed)], 'changed bank')
    return bank


def run_sc05(args: argparse.Namespace) -> None:
    archive, cohort, pins, cfg = sc05_archive()
    source = archive.source
    require = source.require
    digest = source.bench.digest
    arms = build_arms()
    binary_sha = digest(args.binary)
    args.feature_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    feature_stage = args.feature_out.with_name(f".{args.feature_out.name}.staging-{os.getpid()}")

    # ---- Phase 1: Score & seal ALL rankings BEFORE reading crystal references ----
    seal = hashlib.sha256()
    sealed_data = {}
    bank_times_ms = []
    pose_times_us = []
    invalid_count = 0
    unsupported_targets = 0
    total_poses_scored = 0
    top20_poses_scored = 0

    t0 = time.perf_counter()
    with feature_stage.open("w", newline="") as feat_f:
        feat_writer = csv.writer(feat_f, delimiter="\t", lineterminator="\n")
        feat_writer.writerow(list(FC.FEATURE_HEADER))
        for target, files in source.panel().items():
            directory = args.targets / target
            for name in ("ligand.fdmol", "receptor.fdmol", "ligand.pdbqt", "receptor.pdbqt", "box.json"):
                require(digest(directory / name) == files[name]["sha256"], f"input mismatch: {target}/{name}")
            box = json.loads((directory / "box.json").read_bytes())
            pool = {}
            rows_in = []
            keys = []
            for s in source.SEEDS:
                seed = str(s)
                bank = sc05_bank(source, cfg, pins, args.runs, directory, target, seed)
                poses = archive.colony.freeze(bank, cfg.modes)
                require(len(poses) == len(bank.published), "truncated pool")
                pool[seed] = (bank.serials, poses)
                for pose in poses:
                    keys.append((seed, pose.cid))
                    xyz = (f"{i} {x} {y} {z}" for i, (x, y, z) in zip(bank.serials, pose.points, strict=True))
                    rows_in.append(f"{seed} {pose.cid} " + " ".join(xyz))

            cmd = [str(args.binary), str(directory), *map(str, box["center"] + box["size"]), "heavy-only"]
            if args.no_saturation:
                cmd.append("--no-saturation")
            proc = subprocess.run(
                cmd,
                input="\n".join(rows_in) + "\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=120,
            )
            lines = proc.stdout.splitlines()
            require(len(lines) == len(keys) + 1, f"unexpected line count for {target}")
            header = lines[0].split("\t")
            scored = {}
            target_has_unsupported = False
            for line, (seed, cid) in zip(lines[1:], keys, strict=True):
                vals = line.split("\t")
                rec = dict(zip(header, vals, strict=True))
                require((rec["seed"], int(rec["cid"])) == (seed, cid), "output identity mismatch")
                fvals = {c: float(rec[c]) for c in RAW_COLS}
                is_valid = int(rec["valid"]) == 1 and all(math.isfinite(v) for v in fvals.values())
                if not is_valid:
                    invalid_count += 1
                if int(rec["unsupported_flags"]) > 0:
                    target_has_unsupported = True
                scored[seed, cid] = (fvals, int(rec["emp_ns"]), rec)
                total_poses_scored += 1
                pose_times_us.append(int(rec["emp_ns"]) / 1e3)
            if target_has_unsupported:
                unsupported_targets += 1

            for seed, (serials, poses) in pool.items():
                bank_ns = 0
                ids_all = [p.cid for p in poses]
                ids20 = ids_all[:20]
                top20_poses_scored += len(ids20)
                for rank_idx, p in enumerate(poses, 1):
                    fvals, emp_ns, rec = scored[seed, p.cid]
                    bank_ns += emp_ns
                    feat_writer.writerow(
                        [
                            target,
                            seed,
                            p.cid,
                            rank_idx,
                            *(f"{fvals[c]:.12g}" for c in RAW_COLS),
                            rec["hbond_count"],
                            rec["pi_count"],
                            rec["catpi_count"],
                            rec["ionic_count"],
                            rec["hydro_count"],
                            rec["torsion_count"],
                            rec["halogen_count"],
                            rec["valid"],
                            rec["degen_rings"],
                            rec["unsupported_flags"],
                            rec["emp_ns"],
                            rec["lig_heavy"],
                            rec["lig_rot"],
                        ]
                    )
                bank_times_ms.append(bank_ns / 1e6)

                # Rank top-20 pool for every arm (exact ties keep published order).
                orders20 = {}
                for arm_name, w in arms.items():
                    if arm_name == "A00_published":
                        orders20[arm_name] = tuple(ids20)
                    else:
                        orders20[arm_name] = tuple(
                            sorted(ids20, key=lambda cid: linear_score(scored[seed, cid][0], w))
                        )
                seal.update(
                    (
                        json.dumps(
                            [target, seed, pins[target, seed], {k: list(v) for k, v in orders20.items()}],
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode()
                )
                sealed_data[target, seed] = (serials, poses, orders20)

    elapsed_s = time.perf_counter() - t0
    seal_sha = seal.hexdigest()
    require(digest(args.binary) == binary_sha, "binary changed during run")
    FC.write_feature_table(
        args.feature_out, feature_stage,
        FC.feature_identity(kind="sc05_dev_top50", coord_mode="heavy-only", saturation=not args.no_saturation,
                            scorer_binary_sha256=binary_sha, seeds=[int(x) for x in source.SEEDS],
                            targets=list(source.panel()), header=FC.FEATURE_HEADER),
    )
    print(f"[SC05 SEALED] poses={total_poses_scored} top20={top20_poses_scored} elapsed={elapsed_s:.2f}s seal={seal_sha}", flush=True)

    # ---- Phase 2: Labeling pass (reads crystal reference coordinates ONLY now) ----
    arm_hits = {k: [] for k in arms}
    arm_top1_rmsd = {k: [] for k in arms}
    arm_first_rank = {k: [] for k in arms}
    arm_mrr = {k: [] for k in arms}
    arm_per_target = {k: {t: [] for t in source.panel()} for k in arms}
    arm_per_seed = {k: {str(s): 0 for s in source.SEEDS} for k in arms}

    for t, files in source.panel().items():
        case = source.bench.load_case(args.targets / t)
        source.check_files(case, files)
        for s in source.SEEDS:
            seed = str(s)
            serials, poses, orders20 = sealed_data[t, seed]
            ref = source.selection._coordinates([case[-1][i] for i in serials], len(serials))
            rmsd_map = {p.cid: source.selection._rmsd(p.points, ref) for p in poses}
            hits = {cid for cid, r in rmsd_map.items() if r <= 2.0}
            require(
                archive.first((p.cid for p in poses), hits) == int(cohort[t, seed]["first_hit"]),
                f"baseline mismatch at {t}-{seed}",
            )
            for arm_name, order in orders20.items():
                first = archive.first(order, hits)
                arm_first_rank[arm_name].append(first)
                arm_hits[arm_name].append(first)
                arm_top1_rmsd[arm_name].append(rmsd_map[order[0]])
                arm_mrr[arm_name].append(1.0 / first if first > 0 else 0.0)
                arm_per_target[arm_name][t].append(1 if first == 1 else 0)
                if first == 1:
                    arm_per_seed[arm_name][seed] += 1

    # Assert exact PR #373 reproduction and Top-20 oracle invariance
    def topk(arm_name: str, k: int) -> int:
        return sum(1 for r in arm_hits[arm_name] if 0 < r <= k)

    require(topk("A00_published", 1) == 284, f"A00 Top-1 != 284 ({topk('A00_published', 1)})")
    require(topk("A00_published", 3) == 356, "A00 Top-3 != 356")
    require(topk("A00_published", 9) == 394, "A00 Top-9 != 394")
    require(topk("A00_published", 20) == 408, "A00 Top-20 != 408")
    require(topk("A01_vina_inter", 1) == 274, f"A01 Top-1 != 274 ({topk('A01_vina_inter', 1)})")
    require(topk("A02_vinardo_inter", 1) == 277, f"A02 Top-1 != 277 ({topk('A02_vinardo_inter', 1)})")
    require(topk("A03_vina_sum", 1) == 280, f"A03 Top-1 != 280 ({topk('A03_vina_sum', 1)})")
    require(topk("A04_vinardo_sum", 1) == 274, f"A04 Top-1 != 274 ({topk('A04_vinardo_sum', 1)})")
    for arm_name in arms:
        require(topk(arm_name, 20) == 408, f"oracle invariance violated for {arm_name}: {topk(arm_name, 20)}")

    n_attempts = len(cohort)
    results = []
    for arm_name in arms:
        t1 = topk(arm_name, 1)
        t3 = topk(arm_name, 3)
        t5 = topk(arm_name, 5)
        t9 = topk(arm_name, 9)
        t20 = topk(arm_name, 20)
        mrr = sum(arm_mrr[arm_name]) / n_attempts
        med_rmsd = statistics.median(arm_top1_rmsd[arm_name])
        pos_ranks = [r for r in arm_first_rank[arm_name] if r > 0]
        med_first_hit = statistics.median(pos_ranks) if pos_ranks else 0

        # Paired vs A00_published and vs A03_vina_sum
        vs = {}
        for ref_name in ("A00_published", "A03_vina_sum"):
            gains = losses = 0
            per_t = []
            w = tie = l = 0
            for t in source.panel():
                d_list = [a - b for a, b in zip(arm_per_target[arm_name][t], arm_per_target[ref_name][t])]
                gains += sum(1 for x in d_list if x == 1)
                losses += sum(1 for x in d_list if x == -1)
                dt = sum(d_list)
                per_t.append((dt, len(d_list)))
                if dt > 0:
                    w += 1
                elif dt < 0:
                    l += 1
                else:
                    tie += 1
            ci = bootstrap_ci_pp(per_t, n_draws=10000, seed=20261216)
            vs[ref_name] = {
                "gains": gains,
                "losses": losses,
                "net": gains - losses,
                "delta_pp": round(100.0 * (gains - losses) / n_attempts, 2),
                "ci95_pp": list(ci),
                "targets_wtl": [w, tie, l],
            }

        results.append(
            {
                "arm": arm_name,
                "top1": t1,
                "top1_pct": round(100.0 * t1 / n_attempts, 2),
                "top3": t3,
                "top5": t5,
                "top9": t9,
                "top20": t20,
                "mrr": round(mrr, 4),
                "median_first_hit_rank": med_first_hit,
                "median_top1_rmsd": round(med_rmsd, 4),
                "vs_published": vs["A00_published"],
                "vs_vina_sum": vs["A03_vina_sum"],
                "per_seed_top1": arm_per_seed[arm_name],
            }
        )

    payload = {
        "schema": "fd-empirical-rerank-p3-v1",
        "benchmark": "pr373_sc05_dev_top20",
        "hydrogen_mode": "DeterministicVirtual",
        "attempts": n_attempts,
        "targets": len(source.panel()),
        "seeds": list(source.SEEDS),
        "total_poses_scored": total_poses_scored,
        "top20_poses_scored": top20_poses_scored,
        "invalid_score_count": invalid_count,
        "unsupported_flag_targets": unsupported_targets,
        "elapsed_s": round(elapsed_s, 3),
        "median_emp_ms_per_bank": round(statistics.median(bank_times_ms), 4),
        "median_emp_us_per_pose": round(statistics.median(pose_times_us), 3),
        "scorer_binary_sha256": binary_sha,
        "sealed_orders_sha256": seal_sha,
        "results": results,
    }
    FC.atomic_write_text(args.summary_out, json.dumps(payload, indent=2) + "\n")

    print(
        f"{'Arm':22s} | {'T1':>4s} {'%':>6s} | {'T3':>3s} {'T5':>3s} {'T9':>3s} {'T20':>3s} | "
        f"{'MRR':>6s} {'RMSD':>5s} | {'vs A00 (G/L, d pp, CI95)':>28s} | {'vs A03 (G/L, d pp, CI95)':>28s}"
    )
    print("-" * 128)
    for r in results:
        vp = r["vs_published"]
        va = r["vs_vina_sum"]
        print(
            f"{r['arm']:22s} | {r['top1']:4d} {r['top1_pct']:6.2f} | {r['top3']:3d} {r['top5']:3d} {r['top9']:3d} {r['top20']:3d} | "
            f"{r['mrr']:6.4f} {r['median_top1_rmsd']:5.2f} | "
            f"{vp['gains']:3d}/{vp['losses']:<3d} {vp['delta_pp']:+6.2f} [{vp['ci95_pp'][0]:+5.2f},{vp['ci95_pp'][1]:+5.2f}] | "
            f"{va['gains']:3d}/{va['losses']:<3d} {va['delta_pp']:+6.2f} [{va['ci95_pp'][0]:+5.2f},{va['ci95_pp'][1]:+5.2f}]"
        )


def run_pb2(args: argparse.Namespace) -> None:
    """Explicit-H frozen-list reranking on PB2 speed36 (139 targets x 5 seeds)."""
    pb = _load_pb()

    raw = json.loads(args.manifest.read_text())["targets"]
    targets = {t["target_id"]: t for t in raw if t["prep_status"] == "prepared"}
    records = [json.loads(l) for l in (args.full / "fd.jsonl").read_text().splitlines()]
    pb._validate_records(records, raw, list(range(42, 47)))
    lookup = {(r["target_id"], r["seed"]): r for r in records}
    if len(targets) != 139:
        raise ValueError(f"expected 139 prepared targets, got {len(targets)}")

    arms = build_arms()
    binary_sha = sha256_file(args.binary)
    args.feature_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    feature_stage = args.feature_out.with_name(f".{args.feature_out.name}.staging-{os.getpid()}")

    seal = hashlib.sha256()
    sealed_data = {}
    pose_times_us = []
    bank_times_ms = []
    invalid_count = 0
    unsupported_targets = 0
    total_poses_scored = 0
    t0 = time.perf_counter()

    with feature_stage.open("w", newline="") as feat_f:
        feat_writer = csv.writer(feat_f, delimiter="\t", lineterminator="\n")
        feat_writer.writerow(list(FC.FEATURE_HEADER))
        for tid, t in sorted(targets.items()):
            d = Path(t["target_dir"])
            for k in pb.PREPARED_FILES:
                if pb._sha256(d / k) != t["prepared_sha256"][k]:
                    raise ValueError(f"input drift: {tid}/{k}")
            box = json.loads((d / "box.json").read_bytes())
            # Determine exact full prepared ligand serial order from ligand.pdbqt
            lig_atoms, = [a for a, _ in pb.ce.parse_poses(d / "ligand.pdbqt")]
            serials = list(lig_atoms.keys())

            rows_in = []
            keys = []
            pool_meta = {}
            for seed in range(42, 47):
                r = lookup[tid, seed]
                folder = args.full / "fd" / f"{tid}-42" / "out/tasks" / f"{tid}-{seed}"
                poses_path = folder / "poses.pdbqt"
                if pb._sha256(poses_path) != r["poses_sha256"]:
                    raise ValueError(f"pose hash drift: {tid}-{seed}")
                poses = pb.ce.parse_poses(poses_path)
                pool_meta[seed] = (poses, r["pb_pose_checks"], r)
                for rank_idx, (atoms, _) in enumerate(poses, 1):
                    cid = seed * 100 + rank_idx
                    keys.append((str(seed), cid))
                    xyz = (f"{s} {atoms[s][1][0]} {atoms[s][1][1]} {atoms[s][1][2]}" for s in serials)
                    rows_in.append(f"{seed} {cid} " + " ".join(xyz))

            cmd = [str(args.binary), str(d), *map(str, box["center"] + box["size"]), "all-atom"]
            if args.no_saturation:
                cmd.append("--no-saturation")
            proc = subprocess.run(
                cmd,
                input="\n".join(rows_in) + "\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=120,
            )
            lines = proc.stdout.splitlines()
            if len(lines) != len(keys) + 1:
                raise ValueError(f"unexpected line count for {tid}")
            header = lines[0].split("\t")
            scored = {}
            target_has_unsupported = False
            for line, (seed_s, cid) in zip(lines[1:], keys, strict=True):
                rec = dict(zip(header, line.split("\t"), strict=True))
                fvals = {c: float(rec[c]) for c in RAW_COLS}
                if int(rec["valid"]) != 1 or not all(math.isfinite(v) for v in fvals.values()):
                    invalid_count += 1
                if int(rec["unsupported_flags"]) > 0:
                    target_has_unsupported = True
                scored[int(seed_s), cid] = (fvals, int(rec["emp_ns"]), rec)
                total_poses_scored += 1
                pose_times_us.append(int(rec["emp_ns"]) / 1e3)
            if target_has_unsupported:
                unsupported_targets += 1

            for seed in range(42, 47):
                poses, checks, r = pool_meta[seed]
                n_poses = len(poses)
                idxs = list(range(n_poses))
                bank_ns = 0
                for rank_idx in range(1, n_poses + 1):
                    cid = seed * 100 + rank_idx
                    fvals, emp_ns, rec = scored[seed, cid]
                    bank_ns += emp_ns
                    feat_writer.writerow(
                        [
                            tid,
                            seed,
                            cid,
                            rank_idx,
                            *(f"{fvals[c]:.12g}" for c in RAW_COLS),
                            rec["hbond_count"],
                            rec["pi_count"],
                            rec["catpi_count"],
                            rec["ionic_count"],
                            rec["hydro_count"],
                            rec["torsion_count"],
                            rec["halogen_count"],
                            rec["valid"],
                            rec["degen_rings"],
                            rec["unsupported_flags"],
                            rec["emp_ns"],
                            rec["lig_heavy"],
                            rec["lig_rot"],
                        ]
                    )
                bank_times_ms.append(bank_ns / 1e6)
                orders = {}
                for arm_name, w in arms.items():
                    if arm_name == "A00_published":
                        orders[arm_name] = tuple(idxs)
                    else:
                        orders[arm_name] = tuple(
                            sorted(idxs, key=lambda i: linear_score(scored[seed, seed * 100 + i + 1][0], w))
                        )
                seal.update(
                    (json.dumps([tid, seed, {k: list(v) for k, v in orders.items()}], separators=(",", ":")) + "\n").encode()
                )
                sealed_data[tid, seed] = (orders, poses, checks, r)

    elapsed_s = time.perf_counter() - t0
    seal_sha = seal.hexdigest()
    if sha256_file(args.binary) != binary_sha:
        raise ValueError("binary changed during run")
    FC.write_feature_table(
        args.feature_out, feature_stage,
        FC.feature_identity(kind="pb2_speed36", coord_mode="all-atom", saturation=not args.no_saturation,
                            scorer_binary_sha256=binary_sha, seeds=range(42, 47), targets=list(targets),
                            header=FC.FEATURE_HEADER),
    )
    print(f"[PB2 SEALED] poses={total_poses_scored} elapsed={elapsed_s:.2f}s seal={seal_sha}", flush=True)

    # ---- Phase 2: Labeling pass using RDKit symmetry RMSD + PB-valid ----
    import numpy as np

    arm_hits_joint = {k: [] for k in arms}
    arm_hits_sym = {k: [] for k in arms}
    arm_per_target = {k: {} for k in arms}
    for tid, t in sorted(targets.items()):
        d = Path(t["target_dir"])
        _, heavy, ref, _ = FC.verified_geometry(pb, d)
        perms, method = pb.rep.rdkit_symmetry_permutations(d, heavy, ref)
        if method != pb.MEASURED_SYMMETRY_METHOD:
            raise ValueError(f"missing symmetry for {tid}")
        ref_xyz = np.array([ref[s] for s in heavy])
        perms_arr = np.asarray(perms)
        for arm_name in arms:
            arm_per_target[arm_name][tid] = []
        for seed in range(42, 47):
            orders, poses, checks, r = sealed_data[tid, seed]
            joint = []
            sym = []
            for (atoms, _), check in zip(poses, checks, strict=True):
                xyz = np.array([atoms[s][1] for s in heavy])
                sq = ((xyz[perms_arr] - ref_xyz) ** 2).sum(axis=2).mean(axis=1).min()
                is_sym = int(sq <= 4.0)
                sym.append(is_sym)
                joint.append(int(is_sym and check["pb_valid"]))
            if any(joint) != r["top9_joint"] or joint[0] != int(r["top1_sym_rmsd"] <= 2.0 and r["top1_pb_valid"]):
                raise ValueError(f"baseline mismatch at {tid}-{seed}")
            for arm_name, order in orders.items():
                arm_hits_joint[arm_name].append(joint[order[0]])
                arm_hits_sym[arm_name].append(sym[order[0]])
                arm_per_target[arm_name][tid].append(joint[order[0]])

    if sum(arm_hits_joint["A00_published"]) != 359:
        raise ValueError(f"PB2 baseline != 359 ({sum(arm_hits_joint['A00_published'])})")

    n_trials = len(sealed_data)
    results = []
    for arm_name in arms:
        hj = sum(arm_hits_joint[arm_name])
        hs = sum(arm_hits_sym[arm_name])
        vs = {}
        for ref_name in ("A00_published", "A03_vina_sum"):
            gains = losses = 0
            per_t = []
            for tid in sorted(targets):
                dl = [a - b for a, b in zip(arm_per_target[arm_name][tid], arm_per_target[ref_name][tid])]
                gains += sum(1 for x in dl if x == 1)
                losses += sum(1 for x in dl if x == -1)
                per_t.append((sum(dl), len(dl)))
            ci = bootstrap_ci_pp(per_t, n_draws=10000, seed=20240601)
            vs[ref_name] = {
                "gains": gains,
                "losses": losses,
                "net": gains - losses,
                "delta_pp": round(100.0 * (gains - losses) / n_trials, 2),
                "ci95_pp": list(ci),
            }
        results.append(
            {
                "arm": arm_name,
                "joint_top1": hj,
                "joint_top1_pct": round(100.0 * hj / n_trials, 2),
                "sym_top1": hs,
                "sym_top1_pct": round(100.0 * hs / n_trials, 2),
                "vs_published": vs["A00_published"],
                "vs_vina_sum": vs["A03_vina_sum"],
            }
        )

    payload = {
        "schema": "fd-empirical-rerank-p3-v1",
        "benchmark": "pb2_speed36_explicit_h",
        "hydrogen_mode": "Explicit",
        "saturation": not args.no_saturation,
        "trials": n_trials,
        "targets": len(targets),
        "seeds": list(range(42, 47)),
        "total_poses_scored": total_poses_scored,
        "invalid_score_count": invalid_count,
        "unsupported_flag_targets": unsupported_targets,
        "elapsed_s": round(elapsed_s, 3),
        "median_emp_ms_per_bank": round(statistics.median(bank_times_ms), 4),
        "median_emp_us_per_pose": round(statistics.median(pose_times_us), 3),
        "scorer_binary_sha256": binary_sha,
        "sealed_orders_sha256": seal_sha,
        "results": results,
    }
    FC.atomic_write_text(args.summary_out, json.dumps(payload, indent=2) + "\n")

    print(
        f"{'Arm':22s} | {'Joint T1':>8s} {'%':>6s} | {'Sym T1':>6s} | "
        f"{'vs A00 (G/L, d pp, CI95)':>28s} | {'vs A03 (G/L, d pp, CI95)':>28s}"
    )
    print("-" * 108)
    for r in results:
        vp = r["vs_published"]
        va = r["vs_vina_sum"]
        print(
            f"{r['arm']:22s} | {r['joint_top1']:8d} {r['joint_top1_pct']:6.2f} | "
            f"{r['sym_top1']:6d} | "
            f"{vp['gains']:3d}/{vp['losses']:<3d} {vp['delta_pp']:+6.2f} [{vp['ci95_pp'][0]:+5.2f},{vp['ci95_pp'][1]:+5.2f}] | "
            f"{va['gains']:3d}/{va['losses']:<3d} {va['delta_pp']:+6.2f} [{va['ci95_pp'][0]:+5.2f},{va['ci95_pp'][1]:+5.2f}]"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("sc05")
    p_sc.add_argument("--binary", type=Path, required=True)
    p_sc.add_argument("--runs", type=Path, default=SC05_RUNS)
    p_sc.add_argument("--targets", type=Path, default=REPO / "data/local/panel_v2/targets")
    p_sc.add_argument("--feature-out", type=Path, required=True)
    p_sc.add_argument("--summary-out", type=Path, required=True)
    p_sc.add_argument("--no-saturation", action="store_true")

    p_pb = sub.add_parser("pb2")
    p_pb.add_argument("--binary", type=Path, required=True)
    p_pb.add_argument("--manifest", type=Path, required=True)
    p_pb.add_argument("--full", type=Path, default=REPO / "data/local/speed36/full")
    p_pb.add_argument("--feature-out", type=Path, required=True)
    p_pb.add_argument("--summary-out", type=Path, required=True)
    p_pb.add_argument("--no-saturation", action="store_true")

    args = parser.parse_args()
    if args.cmd == "sc05":
        run_sc05(args)
    else:
        run_pb2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
