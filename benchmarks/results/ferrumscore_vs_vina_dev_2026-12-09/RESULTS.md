# Fixed-coordinate FerrumScore S0 reranking on development targets

The inputs are the exact #153 frozen ranked pose lists from FerrumDock’s internal CUDA Vina-profile resident-MC 128×30 runs in #152. All 24 development targets and seeds 42–51 were planned. The CPU FP64 direct reranker scores the existing serialized PDBQT coordinates. The pose lists and coordinates stay fixed. Held-out inputs were untouched.

The sort key is ascending S0 physical total, with the original rank breaking ties at twelve decimal places. This total combines intermolecular LJ repulsion and attraction, the intermolecular steric barrier, and variable intraligand LJ repulsion and attraction. It excludes the box penalty. The S0 direct values and gradients are also implemented for a restricted CUDA chemistry subset. The measured effect concerns ranking within FerrumDock’s frozen Vina-profile lists.

## Planned denominators and valid-pool contrasts

Exact frozen-coordinate lists verified against #152 and #153: 240/240. Complete S0 scoring: 210/240. Unavailable: 30/240.
Scoring receipt statuses: failure 30, measured 210.
Unavailable reasons: unsupported_s0_element 30.

| Endpoint | Original hits / planned | S0 scored hits / planned | S0 unavailable | Original hits in valid pairs | S0 hits in valid pairs | Gains / losses | Paired Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-1 | 120/240 | 89/240 | 30 | 109/210 | 89/210 | 9 / 29 | -9.52 [-25.00, +6.00] |
| Top-3 | 132/240 | 123/240 | 30 | 121/210 | 123/210 | 8 / 6 | +0.95 [-4.29, +7.37] |
| Top-9 | 147/240 | 133/240 | 30 | 133/210 | 133/210 | 0 / 0 | +0.00 [+0.00, +0.00] |

Hit means direct receptor-frame heavy-atom RMSD ≤ 2 Å. Unscored lists stay in the planned denominator and cannot contribute S0 hits. They are separate from scored misses. Paired effects use only the same valid pose lists in both columns, with 10,000 target-cluster bootstrap draws and seed 20261209. Each draw resamples the 24 targets and divides the paired hit difference by its number of scorable keys.

## Rank changes and existing-pool bounds

Original rank one changed in 102/210 valid lists. At least one rank position changed in 210/210. Both original and reranked orders are available in the scalar attempt evidence.
The original Top-3 oracle found 132/240, and original Top-9 oracle found 147/240 hit lists. The entire retained-list oracle is 147/240, for a Top-1 headroom of +11.25 percentage points (95% CI [+3.75, +20.83]). Lists contain at most nine poses. A rank-only permutation preserves the Top-9 hit status for every scorable pair and cannot recover a basin absent from the frozen list.

| Target | Original Top-1/3/9 | S0 scored Top-1/3/9 | Scored / planned | Winner flips | Any rank flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3ptb | 10/10/10 | — | 0/10 | 0 | 0 |
| 10gs | 1/2/4 | 0/3/4 | 10/10 | 8 | 10 |
| 1az8 | 10/10/10 | 10/10/10 | 10/10 | 0 | 10 |
| 1c83 | 9/9/9 | 9/9/9 | 10/10 | 0 | 10 |
| 1c86 | 9/9/9 | 9/9/9 | 10/10 | 0 | 10 |
| 1elb | 0/0/0 | 0/0/0 | 10/10 | 9 | 10 |
| 1epr | 0/0/0 | 0/0/0 | 10/10 | 7 | 10 |
| 1etr | 3/6/6 | 1/3/6 | 10/10 | 8 | 10 |
| 1h1p | 0/0/0 | 0/0/0 | 10/10 | 10 | 10 |
| 1h1q | 0/0/0 | 0/0/0 | 10/10 | 3 | 10 |
| 1hpx | 1/1/4 | 0/2/4 | 10/10 | 7 | 10 |
| 1hsg | 8/9/10 | 7/8/10 | 10/10 | 2 | 10 |
| 1if7 | 0/0/3 | — | 0/10 | 0 | 0 |
| 1jla | 10/10/10 | 2/10/10 | 10/10 | 8 | 10 |
| 1k1i | 0/0/0 | 0/0/0 | 10/10 | 9 | 10 |
| 1ppc | 8/10/10 | 2/9/10 | 10/10 | 7 | 10 |
| 1stp | 10/10/10 | 10/10/10 | 10/10 | 0 | 10 |
| 1t5z | 10/10/10 | 10/10/10 | 10/10 | 0 | 10 |
| 1tlp | 1/1/1 | — | 0/10 | 0 | 0 |
| 1v0p | 0/5/10 | 9/10/10 | 10/10 | 10 | 10 |
| 1x7j | 10/10/10 | 0/10/10 | 10/10 | 10 | 10 |
| 1xow | 10/10/10 | 10/10/10 | 10/10 | 0 | 10 |
| 2p16 | 10/10/10 | 10/10/10 | 10/10 | 0 | 10 |
| 4er1 | 0/0/1 | 0/0/1 | 10/10 | 4 | 10 |

## Original CUDA docking feasibility

These receipts record the feasibility limits of the original CUDA S0 host-MC plan.
Recorded 13/240 GPU attempt receipts. Statuses: failure 10, timeout 3. Unreported planned keys: 227.
Observed target and outcome counts: 10gs timeout 2, 1stp timeout 1, 3ptb unsupported_prepared_element_or_metal 10.
- CUDA S0 host MC exact-budget pilot (timeout), chains 128, job_id 3487_1, local_evals 128, mc_steps 30, seed 42, target 10gs, timeout_seconds 150, wall_seconds 150.06057786208112. No settled work receipt. Repeated timeouts stopped the pilot shards.
- CUDA S0 host MC exact-budget pilot (timeout), chains 128, job_id 3487_1, local_evals 128, mc_steps 30, seed 43, target 10gs, timeout_seconds 150, wall_seconds 150.05270880903117. No settled work receipt. Repeated timeouts stopped the pilot shards.
- CUDA S0 host MC exact-budget pilot (timeout), chains 128, job_id 3586_16, local_evals 128, mc_steps 30, seed 42, target 1stp, timeout_seconds 150, wall_seconds 150.0592032399727. No settled work receipt. Repeated timeouts stopped the pilot shards.
- CUDA S0 host MC exact-budget pilot (unsupported chemistry), attempts 10, chains 128, job_id 3487_0, local_evals 128, mc_steps 30, target 3ptb. Prepared receptor includes calcium. No native S0 output.
- CUDA S0 smaller runtime check (success), chains 128, job_id 3588, joint_evaluations 33794, local_evals 128, mc_steps 1, proposals_attempted 128, seed 42, target 1stp, wall_seconds 41.53. Cold first launch. Outside the exact-budget pilot.
- CUDA S0 smaller runtime check (success), chains 128, job_id 3588, joint_evaluations 49387, local_evals 128, mc_steps 2, proposals_attempted 256, seed 42, target 1stp, wall_seconds 41.92. Subsequent launch in the same CUDA cache. Outside the exact-budget pilot.
- CPU standalone docking admission (unsupported), chains 128, mc_steps 30, target 1stp. Standalone CPU ferrum-s0 dock exited 2. error: ferrum-s0 docking requires explicit --backend cuda
- CPU standalone docking admission (unsupported), chains 128, mc_steps 30, target 1stp. Standalone CPU ferrum-s2 dock exited 2. error: dock: unsupported --backend cpu --mode grid --scoring ferrum-s2 (no implementation for this combination)
- Extended CUDA S0 feasibility probe (cancelled), chains 128, job_id 3589, mc_steps 30, seed 42, target 1stp, timeout_seconds 600. Cancelled when the scope changed to frozen-pose reranking. No terminal docking result.
- Resident CUDA S0 docking admission (unsupported), chains 128, mc_steps 30, target 1stp. The S0 dock parser rejected the resident MC flag before search. The supported experimental CUDA S0 route uses host MC.

## Parameter provenance

FerrumScore’s ferrum-s0-eff-ff-2.2-v1 is a fixed-parameter physical profile. The independent Rust implementation adapts published formulas and constants from Apache-2.0 EFF-Dock revision bc77b3c126b1d383263bf5e5037ab99e0a3dbf87. The pinned EFF-FF 2.2.0 parameter file is Git blob bf1de935fc21783d105216441310a0cebf547058. The formulas document UFF and Bondi/Mantina/RDKit radius provenance. This uses no fitted calibration or learned rescoring. Code licenses and notices do not establish rights for separate calibration datasets.
[Pinned formulas](../../../docs/ferrumscore-effdock.md#pinned-source) · [Third-party notices](../../../THIRD_PARTY_NOTICES) · [Calibration plan](../../../docs/ferrumscore-calibration.md)

## Conclusion

1. Fixed-coordinate S0 scoring covered 210/240 planned lists and changed the original winner in 102.
2. The paired Top-1 effect among scorable lists was -9.52 [-25.00, +6.00] percentage points.
3. The paired Top-3 effect was +0.95 [-4.29, +7.37] percentage points. The full-list Top-9 endpoint is invariant to this reranking.
4. Unscorable lists remain explicit. The separate CUDA feasibility pilot supplies no docking efficacy inference.
5. Any promotion requires a fresh, controlled validation beyond this frozen development-pose pool.

## Reproduction

[CPU rerank launcher](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/rerank.sbatch) · [Rerank worker](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/rerank_worker.py) · [Analyzer](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Environment](environment.json) · [Checksums](SHA256SUMS) · [Feasibility receipts](feasibility.json)

Historical note. The original study code, source digests, original checksums, reproduction commands and any study-specific launchers belong to the pinned pre-removal checkout. View the byte-exact original materials in the [original study directory](https://github.com/eightmm/FerrumDock/tree/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09). That commit pins these materials and does not identify the revision that built the measured binaries.

```sh
SUITE=benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09
sbatch "$SUITE/rerank.sbatch" "$PANEL" "$BINARY" "$RERANK_RAW" "$A_SETTING_ROOT" "$SEAL"
python3 -B "$SUITE/analyze.py" --rerank-private "$RERANK_RAW" --gpu-private "$GPU_RAW" --operational-evidence "$SUITE/feasibility.json" --build-environment "$BUILD_ENV" --out-dir "$OUT"
```
