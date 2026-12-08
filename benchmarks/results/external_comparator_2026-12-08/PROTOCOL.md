# External comparator stage one

## Frozen workload

Use the 24 panel-v1 development cases that also belong to the panel-v2 development split, in the order in [targets.txt](targets.txt). The full panel-v2 development split has 82 cases. The 39 panel-v2 held-out cases are outside this comparison.

| Input manifest | SHA-256 |
| --- | --- |
| Tracked panel-v1 manifest | `1f40f4a923a8418e9337ab2abbcdd90924e592ce460b5fe0b0564187b2777c88` |
| Frozen panel-v2 full manifest | `ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950` |

Each target uses the same frozen preparation, crystal reference and receptor-frame box across engines. FerrumDock reads `receptor.fdmol` and `ligand.fdmol`, and Vina reads their prepared `receptor.pdbqt` and `ligand.pdbqt` counterparts. Both use the center and dimensions in `box.json`. The worker verifies each of the six files against the target checksums. The heavy atoms in `crystal_ligand_heavy.json` map to prepared ligand serials. The loader verifies serial coverage, element consistency and crystal coordinates to within 0.002 Å of the prepared ligand.

## Commands and resource policy

Build the CLI at the recorded revision with Rust 1.85.1 and `cargo build --release --locked --offline -p fd-cli`. The build stage records the binary SHA-256. The worker checks the stage source seal, CLI hash, frozen panel-v2 manifest hash, and Vina binary hash before docking.

| Arm | Low preset | High preset | Fixed options |
| --- | --- | --- | --- |
| Vina 1.2.7 CPU | `--exhaustiveness 2` | `--exhaustiveness 8` | `--cpu 1 --scoring vina --num_modes 9` |
| FerrumDock CPU Monte Carlo | `--exhaustiveness 4` | `--exhaustiveness 16` | `--backend cpu --cpu-threads 1 --scoring vina --optimizer opt00 --search-strategy mc --mc-steps 15 --local-evals 128 --num-modes 9` |
| FerrumDock CUDA resident Monte Carlo | `--exhaustiveness 4` | `--exhaustiveness 16` | Same FerrumDock scoring and search options with `--backend cuda --resident-mc`, one visible GPU and one pinned host CPU |

The 24 targets, ten shared seeds (42 through 51), two presets and three arms yield 1,440 planned rows. A smoke job uses seed 42 and the low preset. Each scheduled target uses one Slurm task bound to one logical CPU. The CPU task alternates between Vina and FerrumDock within the shard, rotating the engine/preset order by seed. CPU and CUDA use the same node in separate allocations, with one GPU per active CUDA task. The bounded arrays can overlap, so the timings reflect possible shared-node contention. Each CUDA shard starts with a fresh disk cache directory, reuses it across its docking subprocesses and removes it when the shard exits. Accounting and task receipts identify placement and affinity. Each engine uses its own search budget.

## Timing, pose evaluation and artifacts

Command end-to-end wall time spans subprocess launch through exit, including engine startup, input loading, grids, search and output. Worker hashing, scheduler wait and downstream RMSD analysis are outside that clock. FerrumDock reports internal stage timings and effort counters when available. The Vina CLI does not expose comparable stage timings. Keep those fields missing. Report per-command latency with the measured allocation and concurrency, including the 150-second timeout policy.

RMSD uses heavy atoms in the receptor frame, with no rigid-body alignment, across ranked output modes. Top-1 uses the first returned pose and top-9 uses the best RMSD among up to nine returned poses. Success requires RMSD at most 2 Å. Validate serial and prepared atom identity before scoring. Count failed runs in the planned denominators. The analysis independently recomputes direct RMSD from the local coordinate receipts. Compare observed wall time or quality only where the measured settings support both arms at a shared threshold. Report timeouts as failures under the 150-second policy. Each arm has two measured settings.

The collector writes one `environment.json` per supplied build, smoke and measurement stage, including failed jobs and any available task receipts. It records Slurm accounting, hardware and binding metadata, binary and input hashes, and scalar run rows in `runs.jsonl.xz`. The archive carries the SHA-256 of each worker coordinate payload. Raw coordinates, crystal structures, machine paths, executable arguments, runtime logs and device UUIDs remain local. Pass `--checksums` only when collecting the final set of collector artifacts in a fresh destination. Analysis outputs have their own evidence chain.

## External executables and rights

- Vina 1.2.7 was pinned to SHA-256 `f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644`, Apache-2.0. [Vina v1.2.7 license](https://github.com/forlilab/AutoDock-Vina/blob/v1.2.7/LICENSE)
- Future AD4-stage tool pins are AutoDock-GPU 1.6 (SHA-256 `37c85ec8ef0e1d6d0c1d7177f31ddc493122b625b309dc8159decf55cc064842`) and AutoGrid 4.2.6 (SHA-256 `6ad31872e63777cb1795b7c211d93921c383163b8bfac77495da82b7902816ff`). AutoDock-GPU source headers identify GPL-2.0-or-later and LGPL-2.1-or-later components. AutoGrid reports GPL-2.0-or-later. An AD4 comparison awaits its grid-generation, parameter, search and pose-validation stage. [AutoDock-GPU licensing](https://github.com/ccsb-scripps/AutoDock-GPU/wiki/) · [AutoDock-GPU releases](https://github.com/ccsb-scripps/AutoDock-GPU/releases) · [AutoGrid source](https://github.com/ccsb-scripps/AutoGrid)
- GNINA and Uni-Dock were unavailable in the cluster command path and shared installation checked for this stage. No additional packages were installed.
- The original structures come from the wwPDB archive under the CC0 1.0 Public Domain Dedication. The scalar archive excludes structures and poses. [RCSB PDB usage policy](https://www.rcsb.org/pages/usage-policy)

Measured results and their scope belong in the stage-one results report once the full receipt set passes analysis.
