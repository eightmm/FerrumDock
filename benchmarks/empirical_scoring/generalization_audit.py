#!/usr/bin/env python3
"""G4 generalization & stratified subgroup audit across all 4 frozen cohorts.

Compares:
  - A00_published
  - A03_vina_sum
  - empirical_core_v1  (vina_inter + vina_intra + 0.6*ionic_attract + 0.4*ionic_repulse + 0.15*hydro_sat + 0.3*halogen)
  - P4_rank_v2_fitted  (weights_rank_v2.kv)

Stratifies by:
  - Ligand heavy atoms (<=20, 21-30, >30)
  - Rotatable bonds (0-2, 3-6, 7-12, 13+)
  - Charged (ionic active) vs Neutral
  - Aromatic-rich (pi active) vs Non-aromatic
  - Halogen-bond active vs Inactive
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import frozen_cache as FC  # noqa: E402

# Set from --scorer-bin in main(); cached feature tables must come from exactly this scorer binary.
SCORER_SHA256: str | None = None


def _load_pb():
    """The PoseBusters v2 runner; refuses a copy that cannot enforce reference-graph verification."""
    return FC.load_pb_runner(REPO)


def _features(path: Path, **identity) -> list[dict]:
    if SCORER_SHA256 is None:
        raise FC.CacheError("identity", "scorer binary hash not set; pass --scorer-bin")
    return FC.load_feature_table(path, FC.feature_identity(
        saturation=True, scorer_binary_sha256=SCORER_SHA256, **identity))

CORE_V1 = {
    "vina_inter": 1.0,
    "vina_intra": 1.0,
    "ionic_attract": 0.6,
    "ionic_repulse": 0.4,
    "hydrophobic_sat": 0.15,
    "halogen_bond": 0.3,
}


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261223
) -> list[float]:
    if not per_target_deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return [round(draws[int(0.025 * (n_draws - 1))], 2), round(draws[int(0.975 * (n_draws - 1))], 2)]


def eval_cohort(name: str, pools: list[dict], arms: dict[str, dict[str, float]], subset: set[str] | None = None) -> dict:
    sub = [p for p in pools if subset is None or p["target"] in subset]
    n_p = len(sub)
    if n_p == 0:
        return {"name": name, "attempts": 0, "targets": 0, "arms": {}}
    arm_res = {}
    arm_pt = {}
    for arm_name, w in arms.items():
        pt = {}
        t1 = t3 = t9 = 0
        mrr = 0.0
        for p in sub:
            if arm_name == "A00_published":
                order = list(range(len(p["hits"])))
            else:
                order = sorted(range(len(p["hits"])), key=lambda i: sum(v * p["rows"][i][k] for k, v in w.items()))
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
            if first > 0:
                mrr += 1.0 / first
            pt.setdefault(p["target"], []).append(1 if first == 1 else 0)
        arm_pt[arm_name] = pt
        arm_res[arm_name] = {"top1": t1, "pct": round(100.0 * t1 / n_p, 2), "top3": t3, "top9": t9, "mrr": round(mrr / n_p, 4)}

    for arm_name in arms:
        for ref_name in ("A00_published", "A03_vina_sum"):
            g = l = 0
            per_t = []
            for t in sorted(arm_pt[arm_name]):
                dl = [a - b for a, b in zip(arm_pt[arm_name][t], arm_pt[ref_name][t])]
                g += sum(1 for x in dl if x == 1)
                l += sum(1 for x in dl if x == -1)
                per_t.append((sum(dl), len(dl)))
            arm_res[arm_name][f"vs_{ref_name}"] = {
                "g": g, "l": l, "delta_pp": round(100.0 * (g - l) / n_p, 2),
                "ci95": bootstrap_ci_pp(per_t),
            }
    return {"name": name, "attempts": n_p, "targets": len({p["target"] for p in sub}), "arms": arm_res}


def load_sc05_pools(features: Path) -> list[dict]:
    orig_path = sys.path[:]
    try:
        archive = SimpleNamespace(**runpy.run_path(str(REPO / "benchmarks/results/steric_colony_cpu_2026-12-16/analyze.py")))
    finally:
        sys.path[:] = orig_path
    source = archive.source
    cfg = SimpleNamespace(fd_backend="cpu", fd_chains=16, fd_steps=2048, fd_local_evals=128, modes=50, fd_steric_comparison_cap=32768)
    feat_map = {}
    sc05_rows = _features(features, kind="sc05_dev_top50",
                          coord_mode="heavy-only", seeds=[int(x) for x in source.SEEDS],
                          targets=list(source.panel()), header=FC.FEATURE_HEADER)
    for row in sc05_rows:
        if int(row['orig_rank']) <= 20:
            feat_map[(row['target'], str(row['seed']), int(row['cid']))] = {k: float(v) for k, v in row.items() if k not in ('target', 'seed', 'cid')}
    pools = []
    for t, files in source.panel().items():
        d = REPO / "data/local/panel_v2/targets" / t
        case = source.bench.load_case(d)
        for s in source.SEEDS:
            seed = str(s)
            run = REPO / "data/local/sc04-measure.ddZfKlPx/attempts" / f"{t}-{seed}"
            rc = json.loads((run / "receipt.json").read_bytes())["exit_code"]
            bank = source.selection.read_selection(run, d / "ligand.pdbqt", s, cfg, exit_code=rc)
            poses = archive.colony.freeze(bank, cfg.modes)[:20]
            ref = source.selection._coordinates([case[-1][i] for i in bank.serials], len(bank.serials))
            rows, hits = [], []
            for p in poses:
                rows.append(feat_map[(t, seed, p.cid)])
                hits.append(1 if source.selection._rmsd(p.points, ref) <= 2.0 else 0)
            pools.append({"target": t, "seed": seed, "rows": rows, "hits": hits})
    return pools


def load_heldout_pools(coord_mode: str, work: Path) -> list[dict]:
    from confirm_p4_heldout import parse_pdbqt_models, rmsd_direct
    path = work / f'heldout_features_{coord_mode}.tsv'
    by_pool: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    panel = json.loads((REPO / "benchmarks/panel_v2/manifest.json").read_text())["targets"]
    held_targets = sorted(k for k, v in panel.items() if v["split"] == "held_out")
    rows_in = _features(path, kind="panel_v2_heldout", coord_mode=coord_mode, seeds=range(42, 52),
                        targets=held_targets, header=FC.HELDOUT_HEADER)
    for row in rows_in:
        key = (row['target'], str(row['seed']))
        by_pool.setdefault(key, []).append((int(row['orig_rank']), {k: float(v) for k, v in row.items() if k not in ('target', 'seed', 'cid')}))

    pools = []
    targets = sorted({k[0] for k in by_pool})
    for t in targets:
        ref_h, hs = {}, []
        for line in (REPO / "data/local/panel_v2/targets" / t / "ligand.pdbqt").read_text().splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and line[77:79].strip() not in ("H", "HD"):
                s = int(line[6:11])
                hs.append(s)
                ref_h[s] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        ref_xyz = [ref_h[s] for s in hs]
        for seed in range(42, 52):
            entries = sorted(by_pool[(t, str(seed))], key=lambda x: x[0])
            models = parse_pdbqt_models(work / f'runs/{t}-{seed}/poses.pdbqt')
            if [r for r,_ in entries] != list(range(1,len(models)+1)):
                raise ValueError(f'heldout pose/feature mismatch {t}-{seed}')
            hits = [int(rmsd_direct([m[s] for s in hs],ref_xyz)<=2.) for m in models]
            pools.append({"target": t, "seed": str(seed), "rows": [e[1] for e in entries], "hits": hits})
    return pools


def load_pb2_pools(features: Path) -> list[dict]:
    import numpy as np
    pb = _load_pb()

    raw = json.loads((REPO / "data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json").read_text())["targets"]
    targets = {t["target_id"]: t for t in raw if t["prep_status"] == "prepared"}
    records = [json.loads(l) for l in (REPO / "data/local/speed36/full/fd.jsonl").read_text().splitlines()]
    lookup = {(r["target_id"], r["seed"]): r for r in records}
    feat_map = {}
    for row in _features(features, kind="pb2_speed36",
                         coord_mode="all-atom", seeds=range(42, 47), targets=list(targets),
                         header=FC.FEATURE_HEADER):
        feat_map[(row["target"], int(row["seed"]), int(row["cid"]))] = {k: float(v) for k, v in row.items() if k not in ("target", "seed", "cid")}
    pools = []
    for tid, t in sorted(targets.items()):
        d = Path(t["target_dir"])
        _, heavy, ref, _ = FC.verified_geometry(pb, d)
        perms, _ = pb.rep.rdkit_symmetry_permutations(d, heavy, ref)
        ref_xyz = np.array([ref[s] for s in heavy])
        perms_arr = np.asarray(perms)
        for seed in range(42, 47):
            r = lookup[tid, seed]
            poses = pb.ce.parse_poses(REPO / f"data/local/speed36/full/fd/{tid}-42/out/tasks/{tid}-{seed}/poses.pdbqt")
            rows, hits = [], []
            for rk, ((atoms, _), check) in enumerate(zip(poses, r["pb_pose_checks"], strict=True), 1):
                rows.append(feat_map[(tid, seed, seed * 100 + rk)])
                xyz = np.array([atoms[s][1] for s in heavy])
                sq = ((xyz[perms_arr] - ref_xyz) ** 2).sum(axis=2).mean(axis=1).min()
                hits.append(1 if (sq <= 4.0 and check["pb_valid"]) else 0)
            pools.append({"target": tid, "seed": str(seed), "rows": rows, "hits": hits})
    return pools


def target_props(pools: list[dict]) -> dict[str, dict]:
    props = {}
    for p in pools:
        t = p["target"]
        for r in p['rows']:
            counts = (r['lig_heavy'], r['lig_rot'])
            item = props.setdefault(t,dict(heavy=counts[0],rot=counts[1],ionic=False,aromatic=False,halogen=False))
            if counts!=(item['heavy'],item['rot']):
                raise ValueError(f'inconsistent ligand properties across seeds: {t}')
            item['ionic'] |= r['ionic_attract']!=0 or r['ionic_repulse']!=0
            item['aromatic'] |= r['pi_parallel']!=0 or r['pi_tshaped']!=0
            item['halogen'] |= r['halogen_bond']!=0
    return props


def strict_roster(section, train, test):
    expected = {(a['target'], b['target']) for a in train for b in test}
    pairs = section['pairs']
    if len(pairs) != len(expected) or {(p['train_id'], p['target_id']) for p in pairs} != expected:
        raise ValueError('leakage audit pair roster mismatch')
    ids = set(section['clean_strict_ids'])
    if (len(ids) != len(section['clean_strict_ids']) or len(ids) != section['clean_strict_count']
            or not ids <= {p['target'] for p in test}):
        raise ValueError('invalid strict roster')
    return ids


def main() -> int:
    global SCORER_SHA256
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-bin", type=Path, default=REPO / "target/release/examples/empirical_rerank_pool")
    parser.add_argument('--sc05-features',type=Path,default=REPO/'data/local/adv_scoring_p3/sc05_features.tsv')
    parser.add_argument('--pb2-features',type=Path,default=REPO/'data/local/adv_scoring_p3/pb2_features.tsv')
    parser.add_argument('--heldout-dir',type=Path,default=REPO/'data/local/adv_scoring_p4_heldout')
    parser.add_argument('--out-json',type=Path,default=REPO/'benchmarks/results/empirical_rerank_p4_2026-12-23/generalization_summary.json')
    parser.add_argument('--leakage-v2', type=Path, help='report new all-pair subsets separately from historical Clean120')
    args = parser.parse_args()
    if args.out_json.exists():
        parser.error('output exists; supply a fresh --out-json')
    SCORER_SHA256 = FC.sha256_file(args.scorer_bin)
    art = json.loads((REPO / "benchmarks/results/empirical_rerank_p4_2026-12-23/artifact_manifest.json").read_text())
    leak = json.loads((REPO / "benchmarks/results/empirical_rerank_p4_2026-12-23/leakage_audit.json").read_text())
    pb2_clean = set(leak["dev_vs_pb2"]["clean_strict_ids"])
    arms = {
        "A00_published": {},
        "A03_vina_sum": {"vina_inter": 1.0, "vina_intra": 1.0},
        "empirical_core_v1": CORE_V1,
        "P4_rank_v2_fitted": art["weights"],
    }

    for mask in range(1,7):
        weights = dict(CORE_V1)
        for bit,fields in enumerate((('ionic_attract','ionic_repulse'),('hydrophobic_sat',),('halogen_bond',))):
            if not mask & (1<<bit):
                for field in fields:
                    weights.pop(field)
        arms[f'core_mask_{mask}'] = weights
    sc05 = load_sc05_pools(args.sc05_features)
    ho_aa = load_heldout_pools('all-atom',args.heldout_dir)
    ho_hv = load_heldout_pools('heavy-only',args.heldout_dir)
    pb2 = load_pb2_pools(args.pb2_features)
    for cohort,n in ((sc05,820),(ho_aa,390),(ho_hv,390),(pb2,695)):
        if len(cohort)!=n or len({(p['target'],p['seed']) for p in cohort})!=n:
            raise ValueError('incomplete or duplicated cohort')

    cohorts = [
        eval_cohort("sc05_dev_82", sc05, arms),
        eval_cohort("heldout_allatom_39", ho_aa, arms),
        eval_cohort("heldout_heavyonly_39", ho_hv, arms),
        eval_cohort("pb2_all_139", pb2, arms),
        eval_cohort("pb2_clean_strict_120", pb2, arms, pb2_clean),
    ]

    audit_sha = None
    if args.leakage_v2:
        audit = json.loads(args.leakage_v2.read_text())
        if audit['schema'] != 'fd-leakage-audit-v2':
            raise ValueError('invalid leakage audit version')
        audit_sha = FC.sha256_file(args.leakage_v2)
        for key, pools in [('dev_vs_held_out', ho_aa), ('dev_vs_pb2', pb2)]:
            roster = strict_roster(audit[key], sc05, pools)
            cohorts.append(eval_cohort(key + '_strict_v2', pools, arms, roster))

    print("=== CROSS-COHORT SPARSE CORE (`empirical-core-v1`) vs BASELINES ===")
    for c in cohorts:
        print(f"\n[{c['name']}] attempts={c['attempts']} targets={c['targets']}")
        for an in arms:
            r = c["arms"][an]
            va = r["vs_A03_vina_sum"]
            vp = r["vs_A00_published"]
            print(f"  {an:20s}: T1={r['top1']:3d} ({r['pct']:5.2f}%) T3={r['top3']:3d} T9={r['top9']:3d} MRR={r['mrr']:.4f} | vs A00 {vp['g']:2d}/{vp['l']:<2d} ({vp['delta_pp']:+5.2f} {vp['ci95']}) | vs A03 {va['g']:2d}/{va['l']:<2d} ({va['delta_pp']:+5.2f} {va['ci95']})")

    # Subgroup audit on PB2 all 139 (cleanest explicit-H multi-family panel)
    props = target_props(pb2)
    subgroups = {
        "heavy_le20": {t for t, v in props.items() if v["heavy"] <= 20},
        "heavy_21_30": {t for t, v in props.items() if 20 < v["heavy"] <= 30},
        "heavy_gt30": {t for t, v in props.items() if v["heavy"] > 30},
        "rot_0_2": {t for t, v in props.items() if v["rot"] <= 2},
        "rot_3_6": {t for t, v in props.items() if 3 <= v["rot"] <= 6},
        "rot_7_12": {t for t, v in props.items() if 7 <= v["rot"] <= 12},
        "rot_13plus": {t for t, v in props.items() if v["rot"] >= 13},
        "ionic_active": {t for t, v in props.items() if v["ionic"]},
        "neutral_only": {t for t, v in props.items() if not v["ionic"]},
        "aromatic_active": {t for t, v in props.items() if v["aromatic"]},
        "non_aromatic": {t for t, v in props.items() if not v["aromatic"]},
        "halogen_active": {t for t, v in props.items() if v["halogen"]},
        "halogen_inactive": {t for t, v in props.items() if not v["halogen"]},
    }
    sub_out = {}
    print("\n=== G4 SUBGROUP AUDIT (PB2 139 targets, Explicit H) ===")
    for sg_name, sg_set in subgroups.items():
        res = eval_cohort(sg_name, pb2, arms, sg_set)
        sub_out[sg_name] = res
        if res["attempts"] == 0:
            continue
        a03 = res["arms"]["A03_vina_sum"]["top1"]
        core = res["arms"]["empirical_core_v1"]["top1"]
        p4 = res["arms"]["P4_rank_v2_fitted"]["top1"]
        a00 = res["arms"]["A00_published"]["top1"]
        print(f"  {sg_name:18s} (T={res['targets']:3d}, n={res['attempts']:3d}): A00={a00:3d} A03={a03:3d} core_v1={core:3d} ({core-a03:+3d} vs A03) p4={p4:3d} ({p4-a03:+3d} vs A03)")

    out_path = args.out_json
    FC.atomic_write_text(out_path, json.dumps({"cohorts": cohorts, "pb2_subgroups": sub_out, "leakage_v2_sha256": audit_sha, "weights": arms}, indent=2, allow_nan=False) + "\n")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
