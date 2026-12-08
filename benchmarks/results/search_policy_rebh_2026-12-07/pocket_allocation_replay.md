# Paired pocket allocation and ranking audit

## Job 2569

The [Stage E report](stage_e_multipocket.md) counted 10 targets × 20 master seeds in each arm. All 600 archived records passed the original runner's completion check. The off-repository `mp_results.json` matches the [provenance checksum](panel_v2_provenance_and_jobs.md). A hit is rank-one receptor-frame direct heavy-atom RMSD ≤2 Å. The primary box is defined from the crystal pocket, so the single-primary control has privileged pocket knowledge.

| First / second arm | Both hit | First only | Second only | Neither | First minus second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three pockets × six / single primary × 18 | 24 | 8 | 46 | 122 | −19 pp |
| Single primary × six / single primary × 18 | 36 | 1 | 34 | 129 | −16.5 pp |
| Three pockets × six / single primary × six | 13 | 19 | 24 | 144 | −2.5 pp |

The 16.5-point single-pocket difference measures the effect of increasing starts on that CLI path. It does not identify a causal share of the 19-point gap across paths. The other 2.5 points combine selection, search and RNG differences. Three of the 46 single-18-only hits had a decoy MP winner. Even perfect replacement of all five decoy winners would recover at most five hits (2.5 points). In 43 single-18-only cases the MP winner was already in the correct pocket.

The original runner recorded one winner per run and deleted its pose outputs. It paired master seeds but used ordinary `dock --box-json` for the single-pocket controls. Pocket searches hash the master seed, pocket ID and start ordinal and retain at most one candidate per start. They rank feasible candidates by direct inter + intra energy. The archived single-pocket score field was populated from the ordinary manifest's search objective, reported score or PDBQT fallback. Those fields are unsuitable for a pooled numerical rank. The original panel cannot recover the primary-only winner from MP losers or evaluate other rankings of its pool.

## Replaying identical trajectories

For a given master seed, collect production CPU pocket outputs at total exhaustiveness 18 and 54 with the same three boxes. The latter is a diagnostic superset of 18 trajectories per pocket. The three replay arms are primary ordinals 0–5, primary ordinals 0–17, and ordinals 0–5 in all three pockets. The primary-18 and three-pocket arms each reserve 18 starts with the same per-start caps. The primary-six arm isolates the effect of admitting decoys with the primary sample held fixed. Collection costs 72 starts per seed. Subset evaluation counts describe receipts attributed to the arms, not independent wall times.

The analyzer checks input/grid digests, search parameters, every terminal identity/seed, and equality of the 18 shared terminal receipts, including errors, work, candidate IDs and scores. It checks each exported pose against its terminal candidate ID and seed, checks the candidate identity recorded in its PDBQT, and compares overlapping exported heavy-atom coordinates by serial at PDBQT precision. It ranks the same unclustered terminal candidate IDs separately by direct common score, grid search objective and grid reported score. A grid-based rank across pockets is a diagnostic only. The CLI exports diversity-filtered poses; the best RMSD among exported members of a subset is an upper bound on the true minimum. A winner without coordinates has unknown RMSD. This test uses one ligand/receptor/frame and the supplied crystal serial map.

With the approved panel inputs described in the provenance record, reproduce with a release binary built at `d92e7c3`. Create a fresh output root and set `P2_DIR`, `FD_BIN` and `OUT` accordingly.

```bash
for seed in 42 45; do
  for width in 6 18; do
    "$FD_BIN" dock --receptor "$P2_DIR/targets/1stp/receptor.fdmol" \
      --ligand "$P2_DIR/targets/1stp/ligand.fdmol" \
      --pocket-set "$P2_DIR/multipocket/1stp_sites.txt" \
      --exhaustiveness "$((3*width))" --seed "$seed" --mc-steps 15 \
      --local-evals 128 --num-modes 54 --cpu-threads 1 --out-dir "$OUT/$seed-$width"
  done
  python3 benchmarks/pocket_allocation_replay.py "$OUT/$seed-6" "$OUT/$seed-18" \
    "$P2_DIR/targets/1stp/crystal_ligand_heavy.json"
done
```

The two 1stp seeds were selected for mechanism inspection: the first panel seed (42) and the first 1stp seed with a decoy winner (45). They cannot estimate a panel-wide effect. The larger mode count requests more geometry for the audit. It does not change the tracked per-start caps.

### Observed CPU results

All four collection runs completed. Across the two seeds all 36 shared terminal receipts were identical, including their per-start caps and actual work. The two runs for each seed jointly exported matching PDBQT coordinates for 17 shared candidates at seed 42 and 15 at seed 45. For each pool, geometry coverage and all RMSDs use candidates exported by either collection run. A candidate exported twice is counted once. Each 18-start arm reserved 46,080 search evaluations and 18 direct rank evaluations. Each six-start arm reserved 15,360 and six respectively.

| Seed | Pool | Candidates / starts | Candidates exported by either run | Init / proposal joint evals | Direct evals | Best RMSD from either export Å | Direct / grid objective / grid reported winner RMSD Å |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | Primary six | 6/6 | 5 | 387 / 9,602 | 6 | 0.925 | 0.925 / 0.925 / 0.925 |
| 42 | Primary 18 | 18/18 | 15 | 1,177 / 28,714 | 18 | 0.925 | 0.925 / 0.925 / 0.925 |
| 42 | Three × six | 18/18 | 17 | 1,423 / 29,912 | 18 | 0.925 | 0.925 / 0.925 / 0.925 |
| 45 | Primary six | 5/6 | 5 | 249 / 8,445 | 5 | 8.681 | 8.901 / 8.901 / 8.681 |
| 45 | Primary 18 | 16/18 | 14 | 879 / 27,467 | 16 | 0.798 | 0.798 / 0.798 / 0.798 |
| 45 | Three × six | 17/18 | 16 | 1,342 / 28,354 | 17 | 8.681 | 42.934 / 42.934 / 42.934 |

All missing candidates in the table were classified `pdbqt_infeasible`. All receipts had exact work and zero unresolved evaluations. Pool rows overlap by design. At seed 42, primary ordinal 2 wins all three rankings in all three pools. At seed 45, all five feasible primary-six candidates had measurable geometry and all missed 2 Å. Grid reported score switched the primary-six winner from ordinal 0 to 1. Admitting the decoys switched the direct winner to decoy A ordinal 4, increasing its RMSD by 34 Å with no change in hit status. Reallocating the 12 decoy starts to the primary pocket recovered a hit at primary ordinal 8 under all three rankings. Both multi-pocket direct winners reproduce the archived Top-1 RMSDs at reported precision. These two seeds demonstrate how allocation and selection can be distinguished without assigning a panel-wide effect to either score space.

### Receptor ensembles

The [ensemble CPU parity test](../../../crates/fd-cli/tests/ensemble_dock_cli.rs) also passed at this revision. It compares a four-start 2×2 receptor/ligand-member ensemble with four one-start 1×1 runs and repeats with reversed member order. It checks start identities, grid reuse within a receptor, distinct grids across receptor geometries, and candidate/pose agreement. A separate fixed-total comparison gives one member pair four starts and each of four member pairs one start. Both arms reserve four starts, 16 proposals, 960 search evaluations and four direct evaluations. The test reconciles actual work separately for each arm and verifies common direct ranking. Running `cargo test -p fd-cli --test ensemble_dock_cli --locked --offline` executed the `ensemble_dock_cli` integration-test binary (21 tests). It passed 16, failed zero, and ignored five hardware tests. Its distinct [common-reference contract](../../../docs/workstreams/20-double-ensemble-docking.md) applies to cross-member ranking. The same-receptor pocket audit supplies no receptor strain calibration or live CPU/CUDA parity result.
