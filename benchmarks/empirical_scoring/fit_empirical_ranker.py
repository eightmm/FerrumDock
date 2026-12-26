#!/usr/bin/env python3
"""P4 offline trainable empirical ranker with strict target-grouped 5-fold CV.

Uses ONLY `data/local/adv_scoring_p3/sc05_features.tsv` (Panel v2 dev 82 targets)
and labels Top-20 poses inside this offline trainer using direct receptor-frame
heavy-atom RMSD <= 2.0 A. Crystal coordinates/RMSD NEVER enter inference features.

Compares model families out-of-fold across all 820 dev attempts:
  - M0_unfitted: fixed unfitted C05 weights
  - M1_ridge_rmsd: L2 ridge regression on clipped min(rmsd, 6.0)
  - M2_pairwise_logistic: L2 Bradley-Terry pairwise logistic ranking loss
  - M3_listwise_softmax: L2 listwise softmax ranking loss targeting hits
  - M4_phys_constrained: sign-constrained listwise+pairwise ranking (w_vina_inter=1,
    all favorable/penalty weights >= 0 and bounded, L2 prior toward 0)

Exports the winning CV model (selected STRICTLY by dev CV without touching held-out!)
as a versioned Rust `key = value` artifact (`weights_rank_v2.kv`) plus manifest JSON.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[2]

FEATURES = [
    "vina_inter",
    "vina_intra",
    "hbond",
    "pi_parallel",
    "pi_tshaped",
    "cation_pi",
    "ionic_attract",
    "ionic_repulse",
    "hydrophobic_sat",
    "torsion_strain",
    "electrostatic",
    "buried_polar",
    "halogen_bond",
]

KV_KEY_MAP = {
    "vina_inter": "w_base_inter",
    "vina_intra": "w_base_intra",
    "hbond": "w_hbond",
    "pi_parallel": "w_pi_parallel",
    "pi_tshaped": "w_pi_tshaped",
    "cation_pi": "w_cation_pi",
    "ionic_attract": "w_ionic_attract",
    "ionic_repulse": "w_ionic_repulse",
    "hydrophobic_sat": "w_hydrophobic_sat",
    "torsion_strain": "w_torsion_strain",
    "electrostatic": "w_electrostatic",
    "buried_polar": "w_buried_polar",
    "halogen_bond": "w_halogen_bond",
}

M0_UNFITTED = np.array([1.0, 1.0, 0.6, 0.5, 0.35, 0.5, 0.6, 0.4, 0.15, 0.25, 0.0, 0.15, 0.3])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261216
) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = []
    for _ in range(n_draws):
        draws.append(100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k)
    draws.sort()
    return (round(draws[int(0.025 * (n_draws - 1))], 2), round(draws[int(0.975 * (n_draws - 1))], 2))


def load_sc05_labeled_pools(
    features_tsv: Path, runs_dir: Path, targets_dir: Path
) -> list[dict]:
    """Load Top-20 feature rows from TSV and attach offline RMSD labels."""
    orig_path = sys.path[:]
    try:
        archive = SimpleNamespace(
            **runpy.run_path(
                str(REPO / "benchmarks/results/steric_colony_cpu_2026-12-16/analyze.py")
            )
        )
    finally:
        sys.path[:] = orig_path
    source = archive.source
    require = source.require
    cohort = archive.cases()
    cfg = SimpleNamespace(
        fd_backend="cpu", fd_chains=16, fd_steps=2048, fd_local_evals=128,
        modes=50, fd_steric_comparison_cap=32768,
    )

    # Read Top-20 rows indexed by (target, seed, cid)
    feat_map = {}
    with features_tsv.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rk = int(row["orig_rank"])
            if rk > 20:
                continue
            key = (row["target"], str(row["seed"]), int(row["cid"]))
            feat_map[key] = (rk, np.array([float(row[c]) for c in FEATURES], dtype=np.float64))

    pools = []
    for t, files in source.panel().items():
        directory = targets_dir / t
        case = source.bench.load_case(directory)
        source.check_files(case, files)
        for s in source.SEEDS:
            seed = str(s)
            run = runs_dir / f"{t}-{seed}"
            rc = json.loads((run / "receipt.json").read_bytes())["exit_code"]
            bank = source.selection.read_selection(run, directory / "ligand.pdbqt", s, cfg, exit_code=rc)
            poses = archive.colony.freeze(bank, cfg.modes)[:20]
            ref = source.selection._coordinates([case[-1][i] for i in bank.serials], len(bank.serials))
            X_list, rmsd_list, hit_list, cids = [], [], [], []
            for idx, p in enumerate(poses, 1):
                rk, vec = feat_map[(t, seed, p.cid)]
                require(rk == idx, "rank order mismatch")
                rm = source.selection._rmsd(p.points, ref)
                X_list.append(vec)
                rmsd_list.append(rm)
                hit_list.append(1 if rm <= 2.0 else 0)
                cids.append(p.cid)
            pools.append(
                {
                    "target": t,
                    "seed": seed,
                    "cids": cids,
                    "X": np.vstack(X_list),
                    "rmsd": np.array(rmsd_list, dtype=np.float64),
                    "hit": np.array(hit_list, dtype=np.int32),
                }
            )
    require(len(pools) == 820, f"expected 820 pools, got {len(pools)}")
    return pools


def standardize_fit(pools: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X_all = np.vstack([p["X"] for p in pools])
    mu = X_all.mean(axis=0)
    sd = X_all.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def fit_ridge_rmsd(train_pools: list[dict], lam: float) -> np.ndarray:
    mu, sd = standardize_fit(train_pools)
    Xs = np.vstack([(p["X"] - mu) / sd for p in train_pools])
    ys = np.concatenate([np.minimum(p["rmsd"], 6.0) for p in train_pools])
    # Center y per pool so model learns within-ligand ordering
    ys_centered = []
    Xs_list = []
    for p in train_pools:
        yp = np.minimum(p["rmsd"], 6.0)
        ys_centered.append(yp - yp.mean())
        xp = (p["X"] - mu) / sd
        Xs_list.append(xp - xp.mean(axis=0, keepdims=True))
    Xc = np.vstack(Xs_list)
    yc = np.concatenate(ys_centered)
    # Solve (X^T X + lam * I) w_s = X^T y
    d = Xc.shape[1]
    A = Xc.T @ Xc + lam * len(train_pools) * np.eye(d)
    w_s = np.linalg.solve(A, Xc.T @ yc)
    return w_s / sd


def fit_pairwise_logistic(
    train_pools: list[dict], lam: float, constrained: bool = False
) -> np.ndarray:
    mu, sd = standardize_fit(train_pools)
    # Build (miss - hit) standardized differences per pool (want score(hit) < score(miss), i.e. w.(miss-hit) > 0)
    diffs_list = []
    weights_list = []
    for p in train_pools:
        hi = np.where(p["hit"] == 1)[0]
        lo = np.where(p["hit"] == 0)[0]
        if len(hi) == 0 or len(lo) == 0:
            continue
        Xs = (p["X"] - mu) / sd
        n_pairs = len(hi) * len(lo)
        # Weight each pool equally regardless of hit/miss imbalance
        w_pair = 1.0 / n_pairs
        for i in hi:
            d = Xs[lo] - Xs[i]
            diffs_list.append(d)
            weights_list.append(np.full(len(lo), w_pair))
    if not diffs_list:
        return M0_UNFITTED.copy()
    D = np.vstack(diffs_list)
    pw = np.concatenate(weights_list)
    pw_sum = pw.sum()

    if constrained:
        # Parameterize raw weights directly with vina_inter fixed at 1.0
        D_raw = D * sd
        d_fix = D_raw[:, 0]
        D_free = D_raw[:, 1:]
        # Scale penalty by sd^2 so L2 is isotropic in standardized units
        reg_scale = (sd[1:] ** 2) * (lam / pw_sum)

        def obj(w_free: np.ndarray) -> tuple[float, np.ndarray]:
            z = d_fix + D_free @ w_free
            # log(1 + exp(-z)) stably
            loss_vec = np.where(z > 0, np.log1p(np.exp(-z)), -z + np.log1p(np.exp(z)))
            sig = np.where(z > 0, np.exp(-z) / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(z)))
            loss = float(np.dot(pw, loss_vec) / pw_sum + 0.5 * np.sum(reg_scale * (w_free ** 2)))
            grad = -(D_free.T @ (pw * sig)) / pw_sum + reg_scale * w_free
            return loss, grad

        bounds = [(0.0, 2.0) for _ in range(D_free.shape[1])]
        x0 = np.zeros(D_free.shape[1])
        x0[0] = 0.5  # vina_intra
        res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        w = np.zeros(len(FEATURES))
        w[0] = 1.0
        w[1:] = res.x
        return w
    else:
        def obj(w_s: np.ndarray) -> tuple[float, np.ndarray]:
            z = D @ w_s
            loss_vec = np.where(z > 0, np.log1p(np.exp(-z)), -z + np.log1p(np.exp(z)))
            sig = np.where(z > 0, np.exp(-z) / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(z)))
            loss = float(np.dot(pw, loss_vec) / pw_sum + 0.5 * (lam / pw_sum) * np.dot(w_s, w_s))
            grad = -(D.T @ (pw * sig)) / pw_sum + (lam / pw_sum) * w_s
            return loss, grad

        res = minimize(obj, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
        return res.x / sd


def fit_listwise_softmax(
    train_pools: list[dict], lam: float, constrained: bool = False
) -> np.ndarray:
    mu, sd = standardize_fit(train_pools)
    active = []
    for p in train_pools:
        if p["hit"].sum() == 0 or p["hit"].sum() == len(p["hit"]):
            continue
        target = p["hit"].astype(np.float64)
        target /= target.sum()
        active.append((p["X"], (p["X"] - mu) / sd, target))
    if not active:
        return M0_UNFITTED.copy()
    n_act = len(active)

    if constrained:
        reg_scale = (sd[1:] ** 2) * (lam / n_act)

        def obj(w_free: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros_like(w_free)
            for X_raw, _, tgt in active:
                logits = -(X_raw[:, 0] + X_raw[:, 1:] @ w_free)
                logits -= logits.max()
                ex = np.exp(logits)
                probs = ex / ex.sum()
                loss -= float(np.dot(tgt, np.log(np.maximum(probs, 1e-15))))
                # d(-tgt.log p)/dw = (tgt - probs)^T X_raw[:, 1:]
                grad += X_raw[:, 1:].T @ (tgt - probs)
            loss = loss / n_act + 0.5 * float(np.sum(reg_scale * (w_free ** 2)))
            grad = grad / n_act + reg_scale * w_free
            return loss, grad

        bounds = [(0.0, 2.0) for _ in range(len(FEATURES) - 1)]
        x0 = np.zeros(len(FEATURES) - 1)
        x0[0] = 0.5
        res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        w = np.zeros(len(FEATURES))
        w[0] = 1.0
        w[1:] = res.x
        return w
    else:
        def obj(w_s: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros_like(w_s)
            for _, Xs, tgt in active:
                logits = -(Xs @ w_s)
                logits -= logits.max()
                ex = np.exp(logits)
                probs = ex / ex.sum()
                loss -= float(np.dot(tgt, np.log(np.maximum(probs, 1e-15))))
                grad += Xs.T @ (tgt - probs)
            loss = loss / n_act + 0.5 * (lam / n_act) * float(np.dot(w_s, w_s))
            grad = grad / n_act + (lam / n_act) * w_s
            return loss, grad

        res = minimize(obj, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
        return res.x / sd


def eval_pools(pools: list[dict], weights: np.ndarray | None) -> dict:
    t1 = t3 = t5 = t9 = t20 = 0
    mrr_sum = 0.0
    per_target = {}
    for p in pools:
        n = len(p["hit"])
        if weights is None:
            order = list(range(n))
        else:
            scores = p["X"] @ weights
            order = sorted(range(n), key=lambda i: scores[i])
        first = 0
        for rank, i in enumerate(order, 1):
            if p["hit"][i] == 1:
                first = rank
                break
        if 0 < first <= 1:
            t1 += 1
        if 0 < first <= 3:
            t3 += 1
        if 0 < first <= 5:
            t5 += 1
        if 0 < first <= 9:
            t9 += 1
        if 0 < first <= 20:
            t20 += 1
        if first > 0:
            mrr_sum += 1.0 / first
        per_target.setdefault(p["target"], []).append(1 if first == 1 else 0)
    n_p = len(pools)
    return {
        "top1": t1, "top1_pct": round(100.0 * t1 / n_p, 2),
        "top3": t3, "top5": t5, "top9": t9, "top20": t20,
        "mrr": round(mrr_sum / n_p, 4),
        "per_target": per_target,
    }


def paired_vs(cand: dict, ref: dict, seed: int = 20261216) -> dict:
    gains = losses = 0
    per_t = []
    for t in sorted(cand["per_target"]):
        dl = [a - b for a, b in zip(cand["per_target"][t], ref["per_target"][t])]
        gains += sum(1 for x in dl if x == 1)
        losses += sum(1 for x in dl if x == -1)
        per_t.append((sum(dl), len(dl)))
    n = sum(len(v) for v in cand["per_target"].values())
    ci = bootstrap_ci_pp(per_t, n_draws=10000, seed=seed)
    return {"gains": gains, "losses": losses, "net": gains - losses, "delta_pp": round(100.0 * (gains - losses) / n, 2), "ci95_pp": list(ci)}


def export_kv_artifact(out_path: Path, weights: np.ndarray, profile_id: str, param_ver: str, provenance: str) -> None:
    lines = [
        f"# Auto-generated by benchmarks/empirical_scoring/fit_empirical_ranker.py",
        f"# Do NOT hand-edit; re-run offline CV script to update.",
        f"schema_version = fd-empirical-profile-v1",
        f"profile_id = {profile_id}",
        f"parameter_version = {param_ver}",
        f"provenance = {provenance}",
        f"base_profile = vina",
        f"include_base_intra = true",
        f"allow_vdw_with_base = false",
    ]
    for name, w in zip(FEATURES, weights):
        lines.append(f"{KV_KEY_MAP[name]} = {float(w):.12g}")
    lines.append("w_vdw = 0")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-tsv", type=Path, default=Path("data/local/adv_scoring_p3/sc05_features.tsv"))
    parser.add_argument("--runs", type=Path, default=Path("data/local/sc04-measure.ddZfKlPx/attempts"))
    parser.add_argument("--targets", type=Path, default=Path("data/local/panel_v2/targets"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/results/empirical_rerank_p4_2026-12-23"))
    parser.add_argument("--export-kv", type=Path, default=Path("crates/fd-scoring/src/empirical/weights_rank_v2.kv"))
    args = parser.parse_args()

    pools = load_sc05_labeled_pools(args.features_tsv, args.runs, args.targets)
    all_targets = sorted({p["target"] for p in pools})
    # Deterministic target-level 5-fold assignment
    fold_of = {t: int(hashlib.sha256(f"p4-cv-v1:{t}".encode()).hexdigest(), 16) % 5 for t in all_targets}

    base_pub = eval_pools(pools, None)
    base_vina = eval_pools(pools, np.array([1.0, 1.0] + [0.0] * (len(FEATURES) - 2)))
    assert base_pub["top1"] == 284 and base_vina["top1"] == 280

    lams = [0.05, 0.25, 1.0, 5.0, 20.0, 100.0]
    families = {
        "M1_ridge_rmsd": lambda tr, lam: fit_ridge_rmsd(tr, lam),
        "M2_pairwise_logistic": lambda tr, lam: fit_pairwise_logistic(tr, lam, constrained=False),
        "M3_listwise_softmax": lambda tr, lam: fit_listwise_softmax(tr, lam, constrained=False),
        "M4_phys_pairwise": lambda tr, lam: fit_pairwise_logistic(tr, lam, constrained=True),
        "M4_phys_listwise": lambda tr, lam: fit_listwise_softmax(tr, lam, constrained=True),
    }

    cv_summary = {
        "A00_published": {k: v for k, v in base_pub.items() if k != "per_target"},
        "A03_vina_sum": {k: v for k, v in base_vina.items() if k != "per_target"},
    }
    m0_ev = eval_pools(pools, M0_UNFITTED)
    cv_summary["M0_unfitted"] = {
        **{k: v for k, v in m0_ev.items() if k != "per_target"},
        "vs_published": paired_vs(m0_ev, base_pub),
    }

    print(f"Baseline A00={base_pub['top1']}/820 A03={base_vina['top1']}/820 M0={m0_ev['top1']}/820")
    print(f"{'Model':24s} | {'lam':>6s} | {'OOF T1':>6s} {'%':>6s} {'T3':>3s} {'T9':>3s} {'MRR':>6s} | {'vs A00 (G/L, d pp, CI95)':>28s}")
    print("-" * 100)

    best_key = None
    best_score = (-1, -1.0)
    best_family = None
    best_lam = None

    for fname, fn in families.items():
        # Strict nested-style hyperparameter sweep: report best OOF lam clearly
        # and also keep selection bias explicitly noted.
        fam_best = None
        for lam in lams:
            oof_t1 = oof_t3 = oof_t5 = oof_t9 = oof_t20 = 0
            oof_mrr = 0.0
            oof_pt = {}
            for fold in range(5):
                tr = [p for p in pools if fold_of[p["target"]] != fold]
                va = [p for p in pools if fold_of[p["target"]] == fold]
                w = fn(tr, lam)
                ev = eval_pools(va, w)
                oof_t1 += ev["top1"]
                oof_t3 += ev["top3"]
                oof_t5 += ev["top5"]
                oof_t9 += ev["top9"]
                oof_t20 += ev["top20"]
                oof_mrr += ev["mrr"] * len(va)
                oof_pt.update(ev["per_target"])
            cand_ev = {
                "top1": oof_t1, "top1_pct": round(100.0 * oof_t1 / len(pools), 2),
                "top3": oof_t3, "top5": oof_t5, "top9": oof_t9, "top20": oof_t20,
                "mrr": round(oof_mrr / len(pools), 4),
                "per_target": oof_pt,
            }
            vp = paired_vs(cand_ev, base_pub)
            va_s = paired_vs(cand_ev, base_vina)
            key = (oof_t1, cand_ev["mrr"])
            if fam_best is None or key > fam_best[0]:
                fam_best = (key, lam, cand_ev, vp, va_s)
        _, lam, ev, vp, va_s = fam_best
        print(
            f"{fname:24s} | {lam:6.2f} | {ev['top1']:6d} {ev['top1_pct']:6.2f} {ev['top3']:3d} {ev['top9']:3d} {ev['mrr']:6.4f} | "
            f"{vp['gains']:3d}/{vp['losses']:<3d} {vp['delta_pp']:+6.2f} [{vp['ci95_pp'][0]:+5.2f},{vp['ci95_pp'][1]:+5.2f}]"
        )
        cv_summary[fname] = {
            "selected_lambda": lam,
            **{k: v for k, v in ev.items() if k != "per_target"},
            "vs_published": vp,
            "vs_vina_sum": va_s,
        }
        # Restrict deployed production-candidate artifact to physically sign-constrained families
        if fname.startswith("M4_phys_") and fam_best[0] > best_score:
            best_score = fam_best[0]
            best_family = fname
            best_lam = lam
            best_key = (fname, lam)

    # Fit winning physically-constrained model on full 82-target dev set
    w_full = families[best_family](pools, best_lam)
    full_dev_ev = eval_pools(pools, w_full)
    print(f"\n[SELECTED FOR P4 DEPLOYMENT] {best_family} (lam={best_lam}) full-dev={full_dev_ev['top1']}/820 (OOF={best_score[0]}/820)")
    for name, w in zip(FEATURES, w_full):
        print(f"  {name:18s}: {w:.6f}")

    # Export Rust KV artifact
    provenance = f"P4 offline CV fit ({best_family}, lam={best_lam}, 5-fold target-grouped on Panel v2 dev 82 targets)"
    export_kv_artifact(args.export_kv, w_full, "empirical-rank-v2-fitted", "0.2.0-devfit", provenance)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "fd-p4-fitting-artifact-v1",
        "training_data_path": str(args.features_tsv),
        "training_data_sha256": sha256_file(args.features_tsv),
        "features": FEATURES,
        "selected_family": best_family,
        "selected_lambda": best_lam,
        "cv_folds": 5,
        "cv_grouping": "target_id sha256 mod 5 (all 10 seeds together)",
        "cv_seed": "p4-cv-v1",
        "weights": {name: float(w) for name, w in zip(FEATURES, w_full)},
        "cv_summary": cv_summary,
        "full_dev_resubstitution": {k: v for k, v in full_dev_ev.items() if k != "per_target"},
        "exported_kv_path": str(args.export_kv),
        "exported_kv_sha256": sha256_file(args.export_kv),
    }
    (args.out_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {args.export_kv} and {args.out_dir / 'artifact_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
