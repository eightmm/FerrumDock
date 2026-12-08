# AutoDock-GPU AD4 comparison

## Workload

Use the same 24 frozen panel-v1 development targets, crystal references and seeds 42–51 as the [Vina and FerrumDock comparison](../external_comparator_2026-12-08/PROTOCOL.md). The target order comes from its [target list](../external_comparator_2026-12-08/targets.txt). The map worker verifies all six prepared files against both frozen manifests. AutoGrid reads the frozen receptor PDBQT and AutoDock-GPU reads the frozen ligand PDBQT with their existing AutoDock atom types and charges. Older results are reused for the FerrumDock CPU/CUDA and Vina arms. The other development targets and all held-out targets are outside this stage.

| Frozen manifest | SHA-256 |
| --- | --- |
| Panel-v1 manifest | `1f40f4a923a8418e9337ab2abbcdd90924e592ce460b5fe0b0564187b2777c88` |
| Panel-v2 full manifest | `ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950` |

The plan schedules 24 targets × 10 seeds × 2 presets, for 480 docking attempts. Presets request four and sixteen Lamarckian genetic algorithm runs per attempt, respectively. Both request `--nev 2048 --heuristics 0 --autostop 0 --lsmet ad`. The requested 2,048-evaluation threshold applies to mean population progress in the GPU search and can be crossed between checks. Record the actual reported floor of the mean and completed run count. The AD4 objective, effort counters and native ranking differ from the prior engines' scoring and search. Compare pose RMSD and elapsed time across engines. Binding scores stay within each scoring method.

## AutoGrid preparation and box encoding

Generate affinity maps for the ligand's unique atom types plus electrostatic and desolvation maps. Include the receptor's frozen atom types, AD4.1 parameters, 0.5 Å smoothing and a distance-dependent dielectric (`dielectric -0.1465`). The generator validates field references, map headers, sample counts and finite values. The benchmark uses each target's maps across all of its docking seeds and presets.

Start from the frozen `box.json`. Both box policies use 0.25 Å spacing, even interval counts and center coordinates serialized to 0.001 Å. `exact` fails if those settings cannot preserve the frozen center and dimensions. `cover` rounds the center to the serialized precision and selects the smallest even count on each axis whose interval covers both original faces. The measurement uses the approved `cover` policy. Across the frozen cohort, serialization shifts each center coordinate by at most 0.0005 Å, and the full width of any axis can expand by up to one 0.5 Å step to keep both requested faces within the grid. Some AD4 grid axes are therefore slightly larger than the boxes requested from Vina. Each map receipt records the original and actual center and size, serialized bounds and per-face expansion. See the [per-target geometry in the results](RESULTS.md) for the measured comparison.

## Execution and outcome

Map preparation uses one bound logical CPU per task. Docking uses one pinned host CPU and one visible CUDA GPU in its own allocation. The job receipts record binding, node, CPU, GPU model and driver. The exact-box smoke used 1C86, seed 42 and the four-run preset. With the requested threshold of 2,048, AutoDock-GPU reported a floor mean of 14,292 evaluations per run after the first generation in that smoke. The smoke verifies execution and pose parsing. [AutoGrid smoke environment](smoke-maps/environment.json) · [Docking smoke receipts](smoke-dock/runs.jsonl.xz)

Command wall time spans AutoDock-GPU startup, map reads, search and output. Map preparation is reported separately per target, with AutoGrid process time and end-to-end preparation and validation time. Per-target median command time summarizes the docking replicates. A single-dock elapsed estimate adds that target's observed preparation time once to an observed command time. Keep the separate components visible so readers can assess map reuse. Native timing fields are reported with their names and missing fields remain missing. The command timeout is 90 seconds and the AutoGrid process timeout is 150 seconds.

Rank poses using the native cluster ranking with DLG/XML agreement, and verify ligand atom identities by prepared serial, name and type. Compute direct receptor-frame heavy-atom RMSD with no alignment. Count a target/seed/preset attempt as successful at top-1 when the first ranked pose is within 2 Å and at top-9 when any of the first nine ranked poses meets that threshold. All planned attempts are in the denominators, including failed maps or docking commands and timeouts. Compare results only over common support in the observed presets, with hardware and grid coverage disclosed. Cross-engine performance claims require overlap at matched quality and comparable effort evidence.

## Receipts and provenance

Collect completed map, docking and smoke jobs with `collect_receipts.py`. Include failed or aborted smoke job IDs and any retries. Stage `environment.json` records Slurm accounting and available system receipts. XZ-compressed JSONL archives retain scalar outcomes, map geometry, file hashes, timing and pose-verification hashes. Raw engine output, coordinates, affinity maps, machine paths, GPU UUIDs and docking scores stay in private scratch. Generate `SHA256SUMS` after the final archive and analysis artifacts exist.

| Tool or data | Pin |
| --- | --- |
| AutoDock-GPU 1.6 CUDA 128-work-item build | `37c85ec8ef0e1d6d0c1d7177f31ddc493122b625b309dc8159decf55cc064842` |
| AutoGrid 4.2.6 | `6ad31872e63777cb1795b7c211d93921c383163b8bfac77495da82b7902816ff` |
| `AD4.1_bound.dat` | `b94d7f46bdae8b3a7f635943cf467c0b1a40f8347284ee18d0876f7ef8c9a9aa` |

AutoDock-GPU's source headers identify GPL-2.0-or-later and LGPL-2.1-or-later components. AutoGrid reports GPL-2.0-or-later. The pinned `AD4.1_bound.dat` declares GPL-2.0-or-later in its file header. RCSB PDB archive data carry CC0 1.0. GNINA and Uni-Dock were unavailable in the probed cluster installation. [AutoDock-GPU licensing](https://github.com/ccsb-scripps/AutoDock-GPU/wiki/) · [AutoGrid source](https://github.com/ccsb-scripps/AutoGrid) · [RCSB PDB usage policy](https://www.rcsb.org/pages/usage-policy)
