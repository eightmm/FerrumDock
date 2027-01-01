# CLI, result artifacts, and run accounting

Use `ferrumdock dock --help` for a complex or conformer ensemble and
`ferrumdock screen --help` for a task manifest. Select the backend, scoring,
search effort and resource limits. FerrumDock chooses the local solver, CUDA
mapping and compatible batch layout for grid docking. Run manifests record the
resolved choices. CUDA grid docking manifests include `cuda_kernels: "rust"`
and `ptx_source: "rust-bundled"`. Explicit tuning flags remain available for
replaying older command lines and running controlled benchmarks.

CUDA LGA and CSA with the existing `--device-diversity` option retain direct-RMSD
heavy-atom coordinates on the GPU across bank and archive updates. Each update
uploads new coordinate rows, the offer order and ranks. The host still owns
candidate generation, parent selection and the search ledger.

## 1. Current command surface

| Command | Current behavior | Output |
| --- | --- | --- |
| `status` | Reports implemented capabilities and CUDA build status without probing hardware. | Text report on stdout. |
| `doctor [--backend cpu\|cuda] [--device-ordinal N] [--smoke] [--json]` | Checks visible devices against the embedded PTX target. CPU selection skips the CUDA loader. Only an explicit smoke requests a context, module and one numerical pair. | Text or `fd-doctor-v1` JSON on stdout. Default discovery reports an absent driver with exit 0. Explicit CUDA or smoke failure exits 1. Invalid arguments or an out-of-range visible ordinal exit 2. |
| `inspect-results` | Inspect a preview or canonical dataset. | Dataset summary on stdout. |
| `validate-results` | Validate a stored dataset. | Pose count on success. |
| `export` | Export supported dataset formats. | Preview SDF, PDBQT or TSV; canonical single-chunk dock TSV. |
| `atom-types` | Lists raw AutoDock labels and explicit Vina XS parameters separately. | Type tables on stdout. |
| `inspect-pdbqt PATH` | Validates atom records and serial uniqueness. Rejects `MODEL` containers and skips topology records. | Atom counts and charge summary on stdout. |
| `inspect-prepared PATH` | Imports an `fdmol-v1` manifest and its PDBQT, validating the declared graph, torsion tree and provenance. | Molecule and atom-map diagnostics with assigned XS types on stdout. |
| `prepared-library` | Pack a list of externally prepared ligand manifests, inspect or verify the library. | Library directory or inspection report. |
| `score-complex` | Scores a prepared input pose. Vina and Vinardo support direct and grid evaluation on CPU and CUDA. AD4 supports CPU direct, CPU grid (including imported AutoGrid maps), and CUDA direct. | Score components and scoring metadata on stdout. |
| `minimize` | Locally optimizes the input pose using Vina or Vinardo on CPU direct/grid or CUDA grid with opt00–opt03. AD4 supports CPU direct and experimental CUDA grid with opt00. | `poses.pdbqt`, `poses.sdf` and `manifest.json` in a new run directory. CPU direct AD4 writes `fd-minimize-direct-v1`. Other routes write `fd-minimize-v1`. |
| `plan` | Validates a design-only docking configuration as a dry run. | Plan on stdout. |
| `score-pair` | Evaluates one CPU reference pair using manual radii/features, explicit XS types, or explicit AD4 types with `--ad4`. | Pair energy and derivatives on stdout. |
| `demo` | Runs CPU BFGS on a synthetic quadratic. | Solution, evaluation counts and termination on stdout. |
| `dock` | Runs single- or multi-seed Monte Carlo grid search on CPU or CUDA. AD4 runs single-seed grid MC with opt00. Experimental external double-ensemble mode accepts receptor and ligand `fdensemble-v1` manifests. | Pose files, score table and versioned manifest for prepared-complex runs. Double-ensemble runs write `fd-dock-ensemble-v1` with selected ligand poses and matched receptor snapshots. |
| `screen` | Streams a JSON task manifest (`fd-screen-manifest-v1`) through CPU or CUDA docking with receptor-grid caching and optional CUDA sharding. `--resume` enables durable task commits. | Docking artifacts under `--out-dir/tasks/<task_id>/` as available, plus `batch_summary.tsv` and `batch_manifest.json` (`fd-screen-batch-v1`) in `--out-dir`. |

### Inputs, execution and exit codes

- Molecular commands require externally prepared inputs. `inspect-pdbqt` checks records, not chemical completeness. `inspect-prepared` checks the paired `fdmol-v1` and PDBQT.
- `dock` takes prepared receptor and ligand `.fdmol` paths and an explicit box
  supplied with `--box-json` or with `--center` and `--size`.
  For grid docking, optional `--seeds S1,S2,...` (unique list, mutually exclusive with `--seed`
  and `--num-seeds`) or `--num-seeds N` runs multiple seeds with a single
  receptor grid build and bounded homogeneous CUDA batch packing (512 MiB
  workspace budget cap per launch, shared with single-seed CUDA grid docking), writing per-seed
  runs under `<out-dir>/seeds/seed_<S>/` alongside `multi_seed_summary.tsv` and
  `multi_seed_manifest.json` (`fd-dock-multiseed-v1`, reporting `status`,
  `seeds_completed`, `seeds_failed`, and per-seed `error` details when any seed
  yields `no_valid_pose` or fails before returning non-zero).
  For grid `dock` and `screen` tasks the default local solver is BFGS
  (`opt00`) through 256 degrees of freedom (six rigid-body coordinates plus
  active torsions). Larger ligands use L-BFGS (`opt01`). A supplied
  `--optimizer` pins that solver and its existing size limits. Search effort defaults to `--mc-steps auto` (`dof-scaled-v1`:
  `(24 + heavy_atoms + 12 * active_torsions).clamp(32, 512)`) and
  `--local-evals auto` (`(96 + 16 * active_torsions).clamp(128, 384)`), or
  accepts positive integers to override either budget. Use `--cpu-threads N` to
  set the thread budget for CPU docking and grid construction. By default, the
  budget is the smallest available CPU limit from Slurm, Linux cgroup quotas,
  process affinity, and Rust's `available_parallelism()`. The budget is capped
  at 1024 threads and defaults to one thread when no limit is available.
  `SLURM_CPUS_ON_NODE` describes the allocation on the node. In a multi-task
  step without `SLURM_CPUS_PER_TASK`, task affinity, or a per-task cgroup limit,
  each process can resolve the same node-wide budget.
  [Slurm srun reference](https://slurm.schedmd.com/srun.html#SECTION_OUTPUT-ENVIRONMENT-VARIABLES)

  Single- and multi-seed CPU grid `dock` build only the XS probe types present in
  the ligand (`build_for_ligand_types`).
  CPU run manifests record the resolved number and limiting source in
  `configuration.cpu_threads` and `configuration.cpu_threads_source`. The
  multi-seed summary manifest records the same fields at the top level.
  This provenance is outside the scientific configuration hash.
  `dock --refine-direct rescore` evaluates retained poses with the declared CPU
  direct objective after either CPU or CUDA grid search. The `minimize`
  refinement option also attempts bounded CPU direct local optimization. The
  default `none` uses grid scoring for the final results. The optional stage
  records grid and direct scores (`direct_refine_evaluations`, `refine_direct_ms`)
  separately in `manifest.json`. `rank` and `rmsd_from_best` describe the
  written poses with the requested receptor-frame heavy-atom RMSD metric.
  For multiple refinement stages, displacement is the direct heavy-atom RMSD
  between the original search candidate and the final pose, not the sum of
  individual movements. Empirical refinement, polish and pre-RMSD reclustering
  record `feasible-recluster-net-rmsd-v3`; earlier journals for these policies
  must not be resumed with the new selection policy. Empirical reclustering
  excludes infeasible candidates when any feasible candidate is available.
  `refinement_rmsd_delta_angstrom` measures the same pose before and after
  refinement in direct atom order. All direct evaluations, including failed
  trials and the final pose check, count toward `direct_refine_evaluations`.
  [Direct refinement](open-decisions.md#q-007-resolution)
  CPU `dock` and `screen` evaluate through prepared evaluators that validate
  the system, grid and receptor fingerprint once (byte-identical artifacts).
  The following `dock` options record their parameters in the run manifest.
  Restraints and diagonal preconditioning require the CPU backend. Halton
  initialization supports CPU search. On CUDA, selecting Halton with Monte
  Carlo automatically selects the resident controller with its device PCG32
  stream. Random-start Monte Carlo uses the host PCG64 stream by default.
  The run manifest records the selected controller and RNG policy.
  - `--restraints-json PATH` reads an `fd-restraints-v1` file of flat-bottom
    distance restraints `{"ligand_serial", "point":[x,y,z] | "receptor_serial",
    "lower_angstrom", "upper_angstrom", "force_constant"}` (PDBQT serials,
    angstrom, kcal/(mol angstrom^2); unknown or duplicate keys, non-finite
    numbers, unresolved serials and more than 4096 entries are exit 2). The
    penalty enters the search objective only (`constraint_penalty`), never the
    reported score or `--refine-direct`. The manifest `configuration` records
    `restraint_count` and `restraints_sha256` (SHA-256 of the file bytes).
    See [final distance windows](#final-distance-windows) for opt-in filtering.
  - `--init-sampler random|halton` (default `random`). `halton` replaces random
    starts with a deterministic scrambled Halton cohort seeded by `--seed`,
    sized to the strategy (`mc` chains, `lga` population, `csa` bank), inside
    the search box. Explicit starts allow no initialization retries, so a start
    whose first local solve fails fails its chain. At most 58 torsions. Recorded
    as `init_sampler`.
  - `--precondition none|diagonal` (default `none`). `diagonal` solves each
    local optimization in diagonal geometry-scaled coordinates (`opt00` and
    `opt01` only); the accepted point comes from the evaluation cache, so a solve
    never exceeds its evaluation budget and all evaluations are counted. Recorded as `precondition`.
  For host-controlled CUDA local solves, `--cuda-mapping block` uses 128
  threads per pose with `opt00` or `opt01`. This explicit experimental
  mapping reserves an incident-pair index per workspace (four bytes per
  atom plus eight per pair plus four bytes) and sums contributions in
  ascending pair order per atom. This replaces unordered updates that led
  to divergent repeat solves on 1HSG. Trajectories can differ from older
  builds or other mappings; [repeat measurements](resident-throughput.md)
  are not a cross-device guarantee. Resident MC rejects block mapping.
  Auto considers thread mapping for
  all solvers and warp mapping for `opt00` and `opt01`. If no permitted
  mapping fits the host resource estimate, local search fails before launch.
  CUDA manifests record the SHA-256 of the executable's bundled PTX under
  `cuda_execution.ptx_sha256`.

  When any is active `config_sha256` includes `restraint_count`,
  `restraints_sha256`, `init_sampler` and `precondition` as applicable.
  `fd_cli::research_api` and the `dock`/`screen` commands share one CPU runtime
  (`fd_cli::cpu_runtime`: prepared grid evaluator, heavy-atom selection and
  local-optimizer defaults).
  Each written `manifest.json` adds a `pose_geometry` object (poses checked and
  valid, finiteness, minimum atom-pair distance (all pairs, bonded and hydrogens included), maximum bond-length
  deviation, violation count and the validator thresholds) from
  `fd_optim::rmsd::validate_pose_geometry`; box feasibility stays per pose in
  `max_box_violation`. `multi_seed_manifest.json` adds
  `ensemble_rmsd_cutoff_angstrom` and `ensemble_poses`: the pooled top
  `--num-modes` poses of all completed seeds. If any pooled pose is feasible,
  discard infeasible fallbacks before applying the optional window or choosing
  a reference. If none is feasible, retain the all-infeasible fallback. Pooling
  is ranked by the seed-independent interaction energy (inter + intra; `pooled_reported_score` re-references it to the pooled best pose, while `seed_reported_score` is each seed's own score, relative to that seed's best pose, and not comparable across seeds) and kept
  only if separated by that RMSD cutoff under the run's `--rmsd-metric`
  (`ensemble_rank`, `seed`, `seed_rank`, `pooled_reported_score`,
  `seed_reported_score`, `rmsd_from_ensemble_best`, `out_dir`). Existing fields and `runs` are unchanged.
- Final mode selection (`dock`, fresh unsharded `screen`, default pose ranking):
  `--rmsd-cutoff ANGSTROM` sets the finite positive minimum heavy-atom
  separation (default 2 Å); `--energy-window KCAL_MOL` sets a finite
  nonnegative, inclusive window above the best search objective before direct
  refinement (default off). A zero window admits exact ties. Neither changes
  the search archive or recovers poses already pruned. Direct minimization
  reapplies the cutoff after coordinates move. Multi-seed pooling applies the
  window to the retained candidates' original search objectives across seeds.
  Custom options are recorded in `pose_selection` and are incompatible with
  empirical ranking, device diversity, AD4, conformer/receptor ensemble docking
  and Parquet export. Multi-pocket docking only accepts the RMSD cutoff.
  `screen` additionally rejects custom selection with resume, sharding, result
  DB or result schema options. `--store-energy-window` is a different storage
  filter. The research entry point is `dock_grid_with_pose_selection`.
- `screen --manifest` accepts a JSON object with a `tasks` array and optional
  `schema_version` set to `fd-screen-manifest-v1`, or a bare task array. Relative
  task paths resolve from the manifest's directory. Task-level seeds and work
  limits (integers or `"auto"` for `mc_steps` and `local_evals`) override the
  corresponding batch CLI defaults. Screen uses the same allocation-aware
  CPU budget and `--cpu-threads N` override as `dock`. The screen
  batch and CPU task manifests record the resolved count and limiting source under
  `configuration.cpu_threads` and `configuration.cpu_threads_source`. An
  override is recorded as `explicit`.

  Ready CUDA tasks on the same resident grid with matching ligand, box,
  spacing, scoring, optimizer, kernel, and budget parameters pack into bounded
  homogeneous GPU launches.
  Eligible mixed ligands can also share a launch (see below). A single-device
  CUDA screen with multiple tasks and at least two in-flight slots overlaps
  output with search when the CPU budget and available cores can accommodate
  the writer. The writer holds admission credits until acknowledgement.
  Prepared-input prefetch remains an explicit benchmark override because its
  producer can hold an additional payload before admission. The
  nominal `--host-budget-mib` (default 65536 MiB) is divided by selected
  devices. The `--device-budget-mib` (default 4096 MiB) and `--max-inflight`
  are per worker on the CUDA shard path. Credits estimate scheduler usage.
  Observed RSS and free VRAM require separate measurement.
  For concurrent resident MC, the host refills each independent stream after
  settling that stream's prior chunk and observing its candidates. A FIFO
  keeps round/slot observation order. This does not change the archive
  boundaries, scientific quota, or number of allowed proposals. See the
  [same-receptor benchmark](external-benchmark-runner.md#same-receptor-stream-comparison)
  for the opt-in 16-task window and alternate warp kernel.
  `screen` also accepts `--refine-direct none|rescore|minimize` and
  `--refine-top-k N` (same semantics as `dock`, running the declared CPU
  direct post-refinement stage after CPU or CUDA grid search; `--refine-top-k` requires
  `rescore` or `minimize`), applied to every task that reaches the output stage
  and recorded in `batch_manifest.json`. Each task and every bucket and batch
  total report `direct_refine_evaluations` and `refine_direct_ms`
  (`refine_direct_ms_total`) separately. Both are 0 when refinement is off or
  never ran (for example a search or preparation failure), and they keep any
  refinement work already spent when a task fails during or after refinement,
  such as an output publication failure.
  `total_evaluations` counts search evaluations only, and `write_ms` covers
  serialization and file writing only. For a task that reaches the output stage,
  `total_ms` is the sum of `prepare_ms`, `grid_build_ms`, `search_ms`,
  `refine_direct_ms` and `write_ms`; stages that did not run are 0.
  [Prefetch](prepared-prefetch.md),
  [Output worker](output-worker.md), [Device runtime](multi-device-runtime.md)

#### Vina 1.2.7 reference example (not a product subcommand)

`cargo run --release --locked --offline -p fd-cli --example vina127_reference -- FIXTURE --chains 8 --seed 42 --dock-only --vina-finalize`
uses the [reference docking finalizer](../benchmarks/results/vina127_reference/FINALIZE.md).
It reports the actual wall energy, counts out-of-box poses, and identifies
poses beyond the comparison energy range. A successful run is not a guarantee
that every pose is in-box. Without `--vina-finalize`, any penalized pose still
fails the probe. For CPU-only [upstream arithmetic](../benchmarks/results/vina127_reference/CPP_SEARCH.md),
add `--cpp-search` instead of `--cpp-order`. This changes table rounding,
accumulation order and the internal search coordinate convention, not the
published atom order or relative translation convention. None of these
options changes `dock` or `screen`.

For the [wide search study](../benchmarks/results/vina127_reference/WIDE.md),
use `--resident-cuda 0 --chains 384 --steps 40 --mapping warp32` with the
same docking finalizer. The limit is 1,024 chains per independent search,
4,096 across a resident batch. `--seed-count` runs independent searches,
not one pooled archive. `--best-only` requires resident CUDA and sets
`search_policy=experimental-best-only-v1 reference=false`: each chain runs
Save on apparent improvements only and retains one best Save minimum. This
changes the trajectory, not just the number of results. Final cross-chain
merge and CPU direct refinement remain unchanged.

#### Private resident MC audit

Use `--audit-resident-mc-work` for replay diagnosis of a single counted
CUDA `dock --resident-mc` run with `--search-evaluation-budget`. This
private switch emits one `FD_RESIDENT_MC_WORK` line per chain after each
normal completed chunk. The tab-separated JSON payload records the seed,
zero-based round and chain, scheduled steps, cumulative device counters,
remaining quota, RNG state and the SHA-256 of current and best pose and
energy fields in FP32. Compare matching inputs, run settings, binaries,
PTX and devices. Discard partial logs after a failed run. The first
different snapshot bounds the divergence to an interval. It cannot
identify an individual solve inside a multi-step chunk.

The trace reads existing host snapshots without changing the launch or
archive schedule. It adds synchronous stderr output, so keep traced
attempts out of performance measurements. The candidate and per-step
diagnostics below remain incompatible with a counted search.

The diagnostic-only `dock` flag `--audit-resident-mc-candidates` is hidden from
`--help` and outside the supported CLI. It may be removed without notice.
The guard admits a single seed with `--backend cuda --resident-mc --search-strategy mc
--rmsd-metric direct --scoring vina --optimizer opt00 --init-sampler random
--refine-direct none --precondition none --exhaustiveness 128 --mc-steps 30
--local-evals 128 --num-modes 9`, with `--restraints-json` and
`--device-diversity` omitted. The budget is 128 chains with 30 proposals per
chain and a cap of 128 local evaluations per minimization. The audit pins
`opt00` even when the optimizer flag is omitted, so the normal device-fit checks reject ligands that would
require an optimizer fallback. The trace writes private candidate coordinates
and selector decisions to stderr. On successful runs of the admitted
configuration it preserves ranked poses, RMSDs and scientific effort.
Trace collection adds I/O to command wall time.
[Candidate-diversity audit](../benchmarks/results/candidate_diversity_audit_2026-12-09/RESULTS.md)

The optional `--audit-resident-mc-every-step` flag is also hidden and
unsupported, and may be removed without notice. It requires
`--audit-resident-mc-candidates` and inherits its full guard. This flag adds
private stderr records at initialization (step 0) and after each of the
30 proposals per chain. The side trace records feasible initialized or newly
accepted current poses and feasible initial or changed best poses. Rejected
trials that never become a chain best remain unobserved. Host archive
admission and selection still use the original 1, 1 and 28 proposal chunks.
The default launch cadence is unchanged. Extra device-to-host copies and
trace serialization affect timings, which are outside parity comparisons.

The hidden, unsupported `--audit-resident-mc-admit-final-current` flag uses
the same bounded search configuration. Run it on its own. The coordinate
trace flags are mutually exclusive with this experiment. After the ordinary
archive update at the final snapshot, it submits feasible current poses
from that snapshot to the existing final clustering and ranking code. New
candidate IDs follow the ordinary archive IDs. The device does the same
search work and launches the same kernels. The diagnostic can change the
returned poses, and records its setting in the run configuration. A single
scalar stderr receipt identifies how many current-state candidates entered
the final selector and which returned ranks came from them. It may be
removed without notice.
[Final-snapshot bank experiment](../benchmarks/results/final_snapshot_bank_2026-12-09/RESULTS.md)

#### Direct CUDA FerrumScore S0 docking

Historical. The FerrumScore runtime is removed and `dock --scoring` accepts
`vina`, `vinardo` or `ad4` only. Earlier S0 evidence remains in
[WS23](workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence).

#### Standalone scoring and minimization

Both subcommands take receptor and ligand `.fdmol` paths. Vina and Vinardo
default to CPU direct mode. `--mode grid` uses 0.375 Å spacing unless
`--spacing ANGSTROM` is given. Both commands accept `--center X,Y,Z` and
`--size X,Y,Z`. The default box encloses the ligand scoring atoms with a
4 Å margin on each side. `minimize` also accepts `--box-json PATH` as an
alternative to center and size.

```sh
ferrumdock score-complex --receptor receptor.fdmol --ligand ligand.fdmol \
  --backend cuda --mode grid --scoring vina --device-ordinal 0
ferrumdock minimize --receptor receptor.fdmol --ligand ligand.fdmol \
  --backend cuda --mode grid --scoring vinardo --optimizer opt01 \
  --local-evals 128 --out-dir minimized
```

CUDA fixed-pose scoring supports direct and grid Vina and Vinardo, including
variable intramolecular terms. The direct kernel sums receptor and ligand pairs
in FP32 and returns their contributions and the box penalty for each supplied
pose. CUDA minimization uses the grid mode for both profiles. CUDA direct AD4 returns four weighted inter- and intramolecular terms and per-site gradients. The CLI reports intermolecular energy plus the torsional entropy correction and lists intramolecular energy separately. The kernel uses FP32 pair arithmetic and FP64 host component sums. Unsupported CUDA
minimization modes and profiles exit 2. A supported request
with an unavailable device or driver exits 1. The CUDA ordinal defaults to
0. CPU minimization supports Vina and Vinardo in both direct and grid mode.

`minimize` defaults to opt00 and a positive local-evaluation cap of 128. It
reports a separate initial observation, actual joint evaluations and
termination. The solver optimizes the declared objective, including the
box penalty. Reported scores use the same score-only convention as
`score-complex`. The existing PDBQT and SDF serializers preserve the prepared
atom order and graph. The run directory must be new. Each file is published
atomically and the manifest appears last, with artifact hashes, both scores,
final pose and work accounting. [Operation details](workstreams/21-native-cuda-operations.md#wave-o23-implementation)

#### Direct AD4 minimization

`ferrumdock minimize --scoring ad4 --receptor receptor.fdmol --ligand ligand.fdmol --out-dir minimized`
runs CPU FP64 opt00 from the supplied coordinates. The initial joint value and gradient count
toward `--local-evals`. The result keeps the optimizer's accepted pose and
records whether it converged, exhausted its budget or stopped its line search.

The output includes `poses.pdbqt`, `poses.sdf` and `manifest.json` with
schema `fd-minimize-direct-v1`. The manifest distinguishes the optimized
search objective (with a box penalty) from AD4 intermolecular plus torsional
energy. It records the AD4 terms, the initial and final score, work
counts and output hashes. The PDBQT header and SDF tags identify the profile.
The equivalent in-memory Rust operation is `fd_cli::research_api::minimize_direct`.

#### Experimental CUDA AD4 grid minimization

```sh
ferrumdock minimize --receptor receptor.fdmol --ligand ligand.fdmol \
  --scoring ad4 --mode grid --backend cuda --optimizer opt00 \
  --local-evals 128 --out-dir minimized
```

This combination uses the native radial AD4 receptor grid with FP32
device evaluation. It requires an explicit positive `--local-evals`
cap. The solver minimizes the grid intermolecular energy plus variable
intramolecular energy and the box penalty. The reported score is the
grid intermolecular energy plus the torsional penalty.

The manifest records native grid provenance, the affinity and charge
channels, CUDA/PTX identity, and actual local joint evaluations. Initial
and final device value-only evaluations appear separately from the solver
cap. This experimental path requires CUDA and terminates with an error
before artifact publication if the device or evaluation fails.

#### Prepared ligand storage

```sh
# From a directory containing externally prepared ligand pairs:
printf '%s\n' a/ligand.fdmol b/ligand.fdmol > paths.txt
ferrumdock prepared-library build --fdmol-list paths.txt --out library
ferrumdock prepared-library inspect library --row 0
ferrumdock prepared-library verify library
```

Paths are relative to the list's directory, one printable ASCII `.fdmol` path
per line. Blank lines, `..`, duplicate paths and symlinked members fail the
build. Each referenced PDBQT must be relative to its manifest. The destination
must not exist. Keep inputs stable during packing. Limits: 16 MiB list, 100,000
rows, 4,096 bytes per path, 2 GiB pack; each ligand has the prepared ensemble
limits (16 MiB manifest, 8 MiB PDBQT, 1,024 atoms and 64 active branches).

`fd-prepared-library-v2` stores the exact paired bytes in list order and
indexes their offsets and SHA-256 digests. `inspect` checks metadata and pack
layout, `--row` checks a zero-based member, and `verify` validates every
member without reopening the source files. Hashes detect accidental damage,
not malicious replacement. Rebuild from prepared pairs, not from retired v1
SMILES snapshots. `dock` takes paths. Reuse a prepared receptor file directly;
no receptor database is needed.

#### Screen from a packed library

```json
{"schema_version":"fd-screen-manifest-v1","tasks":[
  {"task_id":"hit-a","receptor":"receptor.fdmol","ligand_row":0,"box_json":"box.json"},
  {"task_id":"hit-b","receptor":"receptor.fdmol","ligand_row":1,"box_json":"box.json"}
]}
```

```sh
ferrumdock screen --manifest tasks.json --ligand-library library --backend cpu --out-dir run --resume
```

`--ligand-library DIR` is a CLI path, relative to the working directory. All
entries must use a zero-based `ligand_row` instead of `ligand`. Task order and
IDs come from the screen manifest, not the library. Rows can be reused with
different receptors or seeds. One library per invocation. The separate
`--parquet-dir` datasets are not supported with packed input; `--result-db` is. No ligand files are extracted. The reader retains
the library index and open pack, and checks both payload hashes before parsing
each requested row. A `prepared-library.pack#row=N` label identifies the
source in artifacts. Keep both library files immutable for the run. Corruption
is fatal, not a committed preparation failure. Resume additionally verifies
selected bytes during request planning and binds the index digest, ordinal
and pack path. The manifest and index still consume host memory; this is
on-demand payload loading, not constant-memory planning for one million tasks.

`python3 benchmarks/prepared_scale.py library --target 100000 --out inventory.json`
checks byte-level duplicates and shortfalls across one or more library directories.
The offline tool uses temporary SQLite storage and does not establish chemical
uniqueness or add a runtime dependency to FerrumDock.

#### Resident GPU profiling

Add `--profile-stages` to a resident GPU `screen` to include owner-thread
intervals in `batch_manifest.json` → `stage_profile_ms`. For the pooled path,
`resident_plan`, `resident_setup`, `resident_submit`, `resident_wait_snapshot`
and `resident_finalize` measure planning, workspace/input setup, submission,
waiting plus host snapshot reconstruction, and final selection/release.
`resident_fresh` and `resident_rebind` time constructor and rebind attempts
separately. They overlap `resident_workspace`; a failed constructor that
triggers a split contributes to `resident_fresh` before the retry. With
profiling, `resident_workspace_profile` counts fresh/rebind attempts and
failures, explicit idle discards and the highest estimated idle charge of
one owner at settled wave boundaries. It is absent when the pool never
attempted an allocation or rebind. `resident_drop_{unmatched,eviction,solo,grid_load,window_end}`
measure host duration of clearing nonempty idle lists, not CUDA API-level
free/synchronization counts. These are not process VRAM measurements.
`resident_workspace` (allocation or rebind), `resident_starts` (pose and seed
specifications) and `resident_init` (initialization including transfer) are
subsets of setup. `resident_no_pending` counts gaps between the last successful
snapshot settlement and starting a new enqueue when this owner had no pending
MC handles. It excludes startup and shutdown, and overlaps other fields.
`resident_candidate_selection` measures candidate processing. `resident_tail`
overlaps those intervals: first permanently vacated slot to wave drain.
`resident_between_calls` measures the host gap between adjacent pooled calls
within the same worker loop, excluding first and last edges.
`threaded_submit_call` spans job submission through return from the channel
send, including any blocking. `threaded_submit_blocked` is the subset spent
in successful blocking sends after a nonblocking attempt saw a full queue;
it is absent if none occurred. The queue can clear before the blocking send
begins, so this is fallback-call time, not a direct measurement of writer work.
`output_submit_to_writer_start` starts at the same submission timestamp and
ends when the writer begins handling that job.
`writer_finish_to_ack` sums each finished job's wait until the owner begins
acknowledgement; concurrent waits can add up to more than wall time.
`writer_commit_ack` covers owner-side commit and pipeline `finish_write`,
including applicable durability barriers, not just sync time.
`result_db_append` measures artifact-bearing writer appends, including lock
wait and any checkpoint writes, excluding the later checkpoint sync.

On CPU and CUDA, `--profile-stages` also reports `ready_wait_attempts` and
`max_ready_wait_ms` at the top level. The latter measures monotonic wall time
from first eligibility (prepared with a usable grid) to scheduler dispatch,
not to CUDA submission. It includes any intervening eviction and retry delay.
Each dispatched attempt contributes once; maxima combine by maximum across
workers. Tasks restored without dispatch and tasks that fail preparation do
not contribute. With no dispatch, the maximum is null with `ready_wait_reason`
`no-dispatched-attempts`. These are invocation statistics, not per-wave drain
proof. Timing does not supply the scheduler's logical deadline clock.

`scheduler_drain_samples` counts scheduler exits observed with profiling.
`scheduler_drain_max` gives the largest remaining unfinished task count,
running batch count, occupied device slots, grid pins, pending grid loads
and charged device work bytes across those exits. Zero samples yield null
with `scheduler_drain_reason`. The counters overlap: a running batch owns a
slot and grid pin. These are owner-side scheduler counts, not CUDA driver
allocations, in-flight peaks, idle cached grids or proof of process teardown.

`--profile-stages` also records `scheduler_wave_history` at 256-terminal-task
thresholds and owner exits. Only the most recent 512 records are retained;
`scheduler_wave_samples` counts live observations before trimming, not exits.
A burst crossing multiple thresholds creates one actual observation. Counts
are local to one pipeline (including terminal failures and cancellations), not
cumulative across shards/windows. `owner_elapsed_ms` starts at the first
observation check, not process launch; merged records are in merge order.
`max_ready_wait_ms_so_far` is cumulative per owner, not a per-window quantile.
`grid_charge_bytes` includes pending reservations, `work_bytes` is scheduler
work charged to active leases, and `idle_workspace_charge_bytes` counts
settled pool slots at observation. These are nominal charges, not sampled
process VRAM. Idle workspaces are cleared before the exit observation.
A live snapshot can legitimately have outstanding work or writer credits.

With `--resume --profile-stages`, `recovery_profile` adds per-invocation
`count` and cumulative `ms` for sampled operations, not prior replayed work.
`journal_{intent,observe,seal,commit}_sync` time only event-file `sync_all`
(one observation barrier can cover a whole wave); `checkpoint_sync` times
only dirty checkpoint `sync_data`. These exclude initial header, task files,
directories and final publication. `verify_inputs` counts actual pre/post
identity checks. `admission_intent` includes idempotent admission retries,
`db_observe_group` includes group writing and sync after acquiring the journal
lock, and `writer_recv` measures blocking-mode receives, not queue age.
These overlap other counters. The manifest is frozen before the final event;
resuming a finalized run leaves its original measurements intact. Absent keys mean
no corresponding sample. Worker intervals may overlap. **Do not sum the fields
or read them as GPU idle time.** See the [measurement plan](resident-throughput.md).

#### Screen progress

Add `--progress` to `screen` to print a start line, updates on task results
at most once every five seconds, and a final line on stderr after publication.
Counts cover this run's shard. Failed counts include cancellations; `reused`
counts verified prior outcomes, including failures. `eta_s` estimates remaining
task time from new terminal outcomes only. It is initially unknown and excludes
final publication costs. Long tasks may cause gaps. Progress is off by default,
can change across resume and is not a completion marker or a journal identity.

#### Compressed screen results

```sh
ferrumdock screen --manifest tasks.json --ligand-library library --backend cpu \
  --num-modes 9 --result-db --store-modes 3 --out-dir run-db
ferrumdock export run-db --task-id hit-a --out extracted-hit-a
ferrumdock export run-db --top-ligands 100 --out shortlist
ferrumdock export run-db --top-ligands 100 --sdf --out hits.sdf
```

For a CPU or CUDA screen, `--result-db` replaces `tasks/` with one
Zstd-compressed `results.parquet` alongside `batch_summary.tsv` and
`batch_manifest.json`. This is an artifact table, **not** the canonical
`fd-result-v1` or preview dataset. `--store-modes N` is a positive cap applied
**after** search, diversity selection and requested direct refinement. Omit
it to store all returned poses. It cannot increase `--num-modes` or restore
discarded poses. The search effort and requested number of modes remain in
the embedded manifest; `modes_written` counts retained poses.

Join by `task_id`, not physical row order. Each task has `status`,
`failure_kind`, `message`, nullable `best_score`, `modes_written`,
`total_evaluations` and nullable UTF-8 `poses_sdf`, `poses_pdbqt`, `scores_tsv`,
`manifest_json`. Completed rows carry all four texts. `no_valid_pose` carries
only scores and diagnostics; other failures have no artifacts. The summary
output directory is blank and batch `artifact_dir` is null. A completed
batch with failures still returns nonzero. Use `export --task-id` on trusted
local output to extract the stored files into a new directory. Keep the
original batch receipt: extraction checks the database SHA-256 before reading
Parquet. This is an integrity check, not authentication. Extraction scans the
file and does not accept `--top-k`.

With text storage, `--pose-ranking empirical-core-v1 --dump-empirical-pool
--result-db` opts into `result_db_format: text-empirical-pool-v1`. It adds a
nullable UTF-8 `empirical_pool_json` column to the four regular artifact
columns. A completed task retains its full pre-reclustering diagnostic,
including coordinates and features, even with `--store-modes 1`. This can
substantially increase row size. Failed/no-pose rows have no pool. Directory
exports restore `empirical_pool.json` unfiltered; pose filters and SDF-only
exports do not operate on this diagnostic. Journaled DB runs include the
fifth field in the same checksummed checkpoint and commit protocol. Use a
new output root, not a previous build's checkpoint. Export requires a reader
that understands the new format. No format change without the opt-in.
`--pose-store dof` remains incompatible with this diagnostic.

For a separate retry, repeat the original `screen --result-db --resume`
command with `--retry-failed PREVIOUS_DIR` and a **different, separate**
`--out-dir NEW_DIR`. The previous run must be finalized, not a partial run.
Its journal, published summary, manifest and DB are verified read-only. Keep
all inputs, paths, executable and effective settings unchanged. Only `failed`
rows (including no-valid-pose) are run anew, in input order with original IDs,
seeds and budgets. Completed and cancelled rows are excluded. No failures
means no new run. Repeating the retry command resumes the child; its receipt
records the parent journal head. This is additional work, not an in-place
repair or result merge. Unchanged invalid inputs can fail again. For fixed
inputs start a new screen instead.

With `--top-ligands N --sdf --out NEW_FILE.sdf`, the output is one new file
outside the screen. It contains **every stored mode** of each selected task,
in task rank then stored mode order. The original SDF data and scores are
retained with `FD_TASK_ID`, `FD_TASK_RANK` and `FD_MODE` added (one-based
rank and mode). Allow temporary space for the selected SDF data plus output.

`export SCREEN_DIR --top-ligands N --out NEW_DIR` selects up to N completed
**tasks**, ordered by ascending stored `best_score` (full precision, then
lexicographic task ID). It excludes failures and rejects an empty selection.
`index.tsv` lists rank, task ID and score; `tasks/<id>/` contains the four
original files with all **stored** poses. Use a fresh destination outside the
screen directory. This does not rerank poses or deduplicate molecules: for a
ligand ranking, use one task per ligand and a comparable receptor, search box
and scoring protocol. Multiple seeds of a ligand count separately. Don't
combine this flag with `--task-id` or canonical `--top-k`.

Start in a fresh directory on a filesystem supporting hard links. For restart
support, add `--resume` **from the first invocation** and repeat the same
command with the **same executable bytes**. Keep a copy outside the build
output directory if you plan to recompile while the screen runs: a different
binary digest is rejected even with identical arguments. A plain DB run
cannot be upgraded in place. This adds a journal and
one temporary uncompressed checkpoint containing stored task artifacts. Allow
space for both the checkpoint and the DB. Before launching pending work, the
coordinator verifies each committed span against its journal digest and
rebuilds the Parquet writer. DB mode skips per-task staging directories.
A database search wave syncs its individually framed search observations
together before dispatching any of those outputs. The first seal after an
append syncs all outstanding checkpoint bytes under the writer lock. A
worker reply alone is not a durable commit or permission to release credits.
Attempt intents still sync individually. For `--result-db --resume`, the
coordinator collects up to 32 already-ready replies without waiting to fill
a group. It syncs dirty checkpoint bytes under one writer lock, then writes
one hash-chained `db_commit` frame per row in reply order. One journal sync
covers the group before progress or credit release. A later worker error
or stale reply does not discard the valid prefix. A group is not an atomic
transaction: after interruption, any complete verified prefix can be reused.
File-based runs still seal, publish the task directory, then commit separately.
Uncommitted attempts can run again; this does
not resume a partially completed MC trajectory. The staged DB digest is
committed before no-replace publication. After finalization the checkpoint
is removed; keep the journal for verified replay. The three-file counts and
timing for plain DB runs do not include this optional recovery path.
No shards, `--overwrite`, `--parquet-dir` or `--result-schema`.
The writer buffers up to 1,024 rows or 8 MiB of text per group; a larger
row gets its own group (256 MiB row limit). Buffer/codec allocations are not
measured RSS. A database I/O failure aborts publication. A killed process
can leave a temporary file; only consume the DB with its final batch manifest.

#### Multi-pocket `dock` on prepared inputs

```sh
ferrumdock dock --receptor receptor.fdmol --ligand ligand.fdmol \
  --pocket-set sites.txt --out-dir new-run \
  --exhaustiveness 7 --mc-steps 32 --local-evals 64 --seed 42
```

The ASCII `fd-pockets-v1` file takes 2–8 boxes in the prepared receptor
frame, with centers and full edge lengths in angstroms.

```text
fd-pockets-v1
pocket primary 12.8,26.5,14.0 14,14,14
pocket alternate 26,17,16.5 12,12,14
```

IDs have 1–64 ASCII characters, begin with a letter, digit or underscore,
and may also contain dots or hyphens after the first character. IDs and
resolved boxes must each be unique. A repeated ID or a box whose resolved
minimum and maximum corners exactly equal an earlier one returns 2 before
the prepared inputs are read or any output is reserved. Closed boxes may
intersect.
`--exhaustiveness` sets the total starts across all pockets, with at
least one per pocket and at most 4096 overall. `--pocket-start-allocation equal`
is the default and grants four starts to `alternate` and three to `primary`
in the example above.

To prioritize a known pocket, pass `--pocket-start-allocation primary-weighted:ID`
with its exact, case-sensitive ID from the file. Both policies reserve one
start per pocket first. Weighted allocation apportions the remaining starts
with weight four for the named pocket and weight one for each other pocket.
It rounds down each share, then assigns leftover starts by largest remainder,
breaking ties by ascending pocket ID. Equal allocation uses weight one for
every pocket and the same tie rule. The opt-in policy keeps the total
starts and per-start caps fixed.

Each start has an independent seed derived from the master seed, its
length-prefixed ID and its zero-based local ordinal. Reordering rows
preserves the plan's streams and changes the raw file digest.

The pocket set and both prepared inputs use bounded regular-file reads.
Prepared snapshots use the ensemble per-member limits, including 8 MiB of
PDBQT, 16 MiB of manifest text, 4096 bytes per line, 50,000 receptor atoms,
1024 ligand atoms and 64 ligand branches. Each declared PDBQT path must
resolve beneath its manifest directory without symlinks.

The CPU path uses MC, Vina and opt00, with an authoritative ligand graph
and exact receptor-frame symmetry RMSD. Supply one master seed, a new
output directory and explicit positive integer budgets. Optional controls
are `--spacing`, `--num-modes` and `--cpu-threads`. Grid construction uses
the same allocation-aware CPU thread budget as ordinary `dock`.
CUDA, multi-seed or ensemble inputs, separate box flags, direct refinement,
and other search options fail during argument validation.
`--parquet-dir` requires a future dataset schema with source and
contributing pocket identities. The current schema has one box per task.

For each start, MP-1 reserves `M` proposals, `(I + M) × L` search
evaluations and one direct ranking evaluation. Here `M` and `L` are the
explicit proposal and local evaluation caps. The current MC controller
allows `I = 5` initialization attempts including retries. Unused work
stays with the assigned start. Each pocket owns at most one live grid.
A rigid scored atom pair longer than the box diagonal expanded on each
face by the final feasibility tolerance proves that pocket cannot fit
the ligand. Such starts spend zero search work.

The best eligible candidate per start must pass the source-box heavy-atom
feasibility and geometry checks before direct ranking. The coordinates
encoded in the PDBQT writer’s 8.3 fields must also satisfy the same 0.001 Å
box tolerance. A rounding-only miss records both violations and consumes
zero direct rank calls. Eligible candidates retain full precision for ranking.
Sort by direct
intermolecular plus intramolecular energy, in kcal/mol, using a common
ligand and receptor. The usual grid search objective, penalty and Vina
report remain diagnostics. Greedy clustering against energy-ordered
representatives uses the fixed receptor frame and a strict 2 Å symmetry
RMSD threshold. The global `--num-modes` cap applies after pooling.
Representatives record their originating and contributing pocket IDs.

- `plan.json` records immutable inputs and grid digests, sorted quotas,
  overlap pairs, per-start RNG seeds, work and output reservations. The
  `start_allocation` object identifies the policy and primary ID, if set.
  The output reservation includes preserved source atom records and remarks.
  The writer charges the exact bytes before each ledger or artifact write.
- `work-ledger.jsonl` records reservation, dispatch and terminal receipts.
  Each terminal is identified by pocket, start ordinal and attempt. Rows
  report initialization and proposal work, direct rank calls, unresolved
  work and unused quota. A dispatch without a synced terminal has unknown
  completion. Independent pockets continue after a recoverable grid or
  evaluator failure.
- `pose-NNNNNN.pdbqt` preserves the ligand mapping and adds pocket lineage
  and the common rank energy in a `REMARK FERRUMDOCK` line. The Vina remark
  retains the originating search report.
- `manifest.json` publishes last with artifact digests, terminal status,
  `start_allocation`, pooled ranks, per-pocket scores,
  timings, grid counts and memory fields.
  The plan and final manifest record the resolved budget in `cpu_threads`
  and its provenance in `cpu_threads_source`.
  Grid value bytes describe the array payload. Linux RSS samples describe
  process memory before and after building a grid. Neither is peak RSS.

Opt-in `--pocket auto` replaces `--pocket-set` (the two are mutually
exclusive; a set file named `auto` is still a manual set). It routes the
receptor-only enclosed-cavity detector (`fd-scoring::pocket_detection`,
default configuration) into the same allocator: input is the XS-typed
heavy atoms of the loaded prepared receptor at profile radii in the exact
receptor frame, with no ligand or pose use. One to `min(--exhaustiveness, 8)`
proposals, ordered by volume, share the unchanged `--exhaustiveness`
total; the rest are counted as `truncated` (also warned on stderr). Only
closed cavities are found. No cavity or a detector bound failure returns 2
before any artifact is reserved. Detected proposals pass the same strict
uniqueness check as a manual set: two proposals with exactly equal resolved
corners return 2 after the receptor is loaded and before start allocation or
any artifact is reserved. A duplicate proposal is not dropped, coalesced or
retried; the run fails. The plan adds `pocket_source` and
`pocket_detection` (configuration, frame, atom count, truncation and each
cavity's bounds and volume), and `pocket_set_sha256` hashes the equivalent
`fd-pockets-v1` text. `pocket_detection.profile` records the radius profile
in its emitted spelling, the capitalized `"Vina"` (not the CLI value `vina`),
because multi-pocket dock requires `--scoring vina`. Manual plans are unchanged.

Success returns 0. A complete all-miss writes its ledger and manifest,
returns 1, and emits no pose files. An execution or output failure returns
1 and marks the manifest incomplete when publication remains possible.
An absent manifest means the run did not finish publication. A conflicting
or invalid invocation returns 2. Existing destinations are preserved.
[Search box and final feasibility](search-and-pose-spec.md#5-search-box-validity-and-penalties)

#### External double-ensemble `dock` (experimental, Wave O18)

This mode searches supplied receptor and ligand conformer ensembles. Prepared
`fdensemble-v1` inputs work without optional Python packages. Optional
`tools/generate_ensemble.py` bundles prepared members using Python's standard
library. The bundle contains `ensemble.fdensemble`, `generation.json`, and
prepared snapshots. This example creates a receptor bundle containing one
reference member:

```sh
python3 tools/generate_ensemble.py receptor \
  --reference rec-a fixtures/mini_receptor.fdmol --state-id prepared-receptor \
  --frame pocket --center 3.5,-0.5,2 --size 10,10,10 --out receptor-bundle
```

Use repeatable `--member ID FDMOL` arguments for alternates.
`--atom-map ID JSON` supplies a complete JSON object from reference serial
strings to member serial integers when correspondence is ambiguous.
`--mobile REFERENCE_SERIAL` identifies receptor side-chain atoms. The tool
retains the reference and records its RMSD diversity and comparable-energy
filters. Ligand RMSD uses rigid alignment and checks up to 32 mappings for
equivalent terminal atoms. Receptor RMSD uses the declared frame. The default
1.0 Å nonbonded heavy-atom cutoff screens for near-coincidence. Energy
filtering for supplied members uses `--energy-label MODEL UNIT REFERENCE`
and `--energy ID VALUE` rows.

With RDKit 2026.9.3 and Meeko 0.8.0, ligand mode accepts
`--etkdg ATTEMPTS --source-sdf SDF --preparation-json JSON`. It verifies the
source and atom map from the external preparation record, uses seeded ETKDGv3 and MMFF94,
and records generator outcomes. The Rust runtime consumes the prepared
bundles directly. Pass the two manifests to `dock` with a new output directory:

```text
ferrumdock dock --receptor-ensemble PATH --ligand-ensemble PATH \
  --out-dir NEW --mc-steps N --local-evals N \
  --ensemble-max-proposals N --ensemble-max-evaluations N \
  [--ensemble-policy equal|adaptive] [--ensemble-starts N] \
  [--ensemble-stage1-starts N] [--ensemble-stage2-starts N] \
  [--ensemble-stage2-pairs N] [--ensemble-exploratory-pairs N] \
  [--seed N] [--spacing A] [--num-modes N] \
  [--backend cpu|cuda] [--device-ordinal N | --devices LIST] \
  [--cpu-threads N]
```

Work limits and allocation quotas are positive integers. Equal allocation
is the default and uses one `--ensemble-starts` per pair unless specified.
Adaptive allocation requires all four stage quota flags and rejects
`--ensemble-starts`. Stage 1 grants `--ensemble-stage1-starts` to every pair.
At the barrier, valid matched-direct scores and receptor-frame pose diversity
determine which pairs advance. The pair cap `--ensemble-stage2-pairs` includes
the protected reference pair and up to `--ensemble-exploratory-pairs` pairs
from distinct non-reference receptor states. A supported pair that reported
bounded broad starts with no feasible pose can qualify for exploration
without a Stage 1 rank. Unfilled exploratory slots return to
eligible ranked work. Each promoted pair receives `--ensemble-stage2-starts`
new starts. The reservation covers both stages and the ledger charges actual
effort per start. `--device-ordinal` is CUDA-only, while
`--cpu-threads` is CPU-only. The path uses Vina `opt00` with
host-controlled Monte Carlo by default. CUDA `--resident-mc` packs explicit starts
from the same pair and evolves each chain with device RNG. The manifest records
`resident-mc` and its RNG policy. Both modes use the same seed derivation,
per-start initialization and work caps. Each logical pair/start gets one explicit ligand
conformer start, initialized with seeded rigid translation and rotation and
zero torsion offsets. Initialization retries are disabled. Start ordinals and output ordering follow lexicographic member order within
each stage, independent of worker scheduling.
On CPU, independent ligand/start jobs for the current receptor share its
immutable grid. The runtime uses up to the CPU thread budget and caps
concurrency at the number of available jobs. The compatibility override
`--ensemble-workers N` requests a lower cap.
CUDA `--devices 0,1,...` assigns whole receptor groups to the listed devices in
round-robin order. Each device owns its CUDA session and builds each assigned
receptor grid once per stage in which it has work. Focused starts stay on
the same device as their receptor's broad starts. The work ledger and manifest
record each start's assigned
CUDA ordinal. Parallel ledger events can interleave; join dispatch and terminal
rows by `start_ordinal`. Each logical start keeps its original seed. The common box and coordinate frame come from the two
manifests; no automatic alignment is performed.

Proposal reservations use `starts * mc_steps`. Evaluation reservations use
`starts * ((mc_steps + 1) * local_evals + 1)`. Both are checked before dispatch.
Adaptive reservations count all Stage 1 starts plus the Stage 2 pair cap times
starts per promoted pair. The
candidate-pool objective is matched-receptor raw Vina direct intermolecular
plus intramolecular energy, an empirical interaction and ligand strain
estimate that omits receptor conformational energy. Search penalties, pose validity and per-start
reported scores remain separate. One best feasible candidate is retained per
start, then CPU direct rescoring is performed once per candidate. Clustering
uses exact symmetry-aware ligand heavy-atom RMSD in the receptor frame. It
keeps the first basin within the configured cutoff and retains the best
candidate per receptor in each basin, with the final set capped by
`--num-modes`.

Both inputs use ASCII `fdensemble-v1` manifests with `key=value` headers and
space-delimited member and mapping rows. This example maps a single atom in a
synthetic receptor member.

```text
fdensemble-v1
role=receptor
state_id=state-A
reference=rec-A1
frame=prepared-frame-1
center=1.0,2.0,3.0
size=20.0,20.0,20.0
member rec-A1 members/rec-A1.fdmol prep-tool-1.0
atom rec-A1 C1 1
```

The ligand manifest uses `role=ligand`; its member and atom rows have the same
shape. `reference` and `frame` are
preparer-declared identifiers. Member paths
are relative `fdmol-v1` paths rooted at the manifest directory and may not
contain symlinks, `.` or `..` traversal. Keep the input files and their
directory tree stable during loading. `member` rows declare member ID,
relative path and generator ID. `atom` rows map every atom, including
hydrogens, from member ID and canonical atom ID to prepared serial. Receptor
`mobile CANONICAL_ID` rows identify optional mobile side-chain atoms across the
ensemble. Inputs are capped
at 32 members per ensemble, 1024 pairs, 4096 logical starts, and 64 MiB of
original snapshots per ensemble. Fixed atoms use a 0.001 A tolerance.

Members must retain the same prepared graph/types and exact numeric partial
charges. Optional formal charge, isotope and retained-parent identity must
match, including the absence of an annotation. The loader checks relative bond
geometry and stereochemistry while allowing rigid rotations and valid torsions.
Mapped ligand bond lengths and angles may differ by up to 0.15 Å and 15°
from the reference. Ordinary double-bond geometry allows up to 30° projected
twist from coplanarity. The loader also checks the absolute and relative
geometry of mobile side-chain bonds and angles. Recognized Meeko atom and
hydrogen mappings are validated. Supported stereo declarations require the
same plain SMILES spelling and a complete verified canonical map. The preparer
establishes absolute stereo and chemical state and declares the common frame.

The command reserves a new output directory before search.
`work-ledger.jsonl` (`fd-dock-ensemble-work-v1`) records the reserved work,
dispatched attempts, and completed outcomes. Adaptive runs add a `barrier`
with Stage 2 decisions and final `pair-terminal` rows for `completed`,
`pruned`, `failed`, and `unsupported` pairs. After an interruption, use
newline-terminated rows as evidence and treat a dispatch without a terminal
row as having unknown effort. Automatic resume remains open. An existing
destination is rejected before another search starts.

`manifest.json` (`fd-dock-ensemble-v1`) is published last. It records input and
molecular artifact SHA-256 digests, per-start and per-candidate outcomes, and the known
portion of any interrupted work. Each selected ligand pose links to a matched
receptor PDBQT and a loadable `fdmol-v1` snapshot. Invalid combinations such as
singleton inputs, explicit CLI box arguments, automatic budgets,
and overwrite options exit 2 before dispatch. Runtime failures exit 1. See
[WS20](workstreams/20-double-ensemble-docking.md) for the remaining comparison
and implementation gates.

Exit 0 indicates success. Exit 1 covers execution failures, including a demo
that fails to converge and a docking search with `no_valid_pose`. Exit 2 covers
usage and validation errors.

### Final distance windows

`dock --backend cpu --restraints-json windows.json --refine-direct minimize
--require-restraints` requires one prepared Vina or Vinardo pair, `--seed` or its
default and a nonempty file. Omit seed lists, `--num-seeds`, Parquet, ensembles
and pocket sets. Example file for the prepared 3ptb serials (illustrative
geometry only, not a binding hypothesis):

```json
{"schema":"fd-restraints-v1","restraints":[
  {"ligand_serial":1,"receptor_serial":1,"lower_angstrom":5,"upper_angstrom":12,"force_constant":10},
  {"ligand_serial":1,"point":[-2,13,15],"lower_angstrom":0,"upper_angstrom":5,"force_constant":2}
]}
```

The existing grid search uses the sum of the flat-bottom penalties. Direct
minimization removes those penalties. A rejected minimization cannot fall back
to the guided start. Test every inclusive interval on final FP64 coordinates
before file rounding, even at zero weight. Only box-feasible survivors enter
clustering, ranking and direct intramolecular reference selection. If none
survive, exit 1 with `no_valid_pose`, an empty score table and no pose files.
The configuration hash includes `require_restraints=true`; effort records
`restraint_release_rejected`, `restraint_outside_windows` and
`restraint_inside_windows` before final mode selection. This is a distance
filter, not a chemical interaction classifier or SMARTS search.

### Population diversity on CUDA

For benchmark and replay runs, `dock` and `screen` accept
`--device-diversity` to enable direct receptor-frame FP64
RMSD decisions for `--backend cuda --search-strategy csa|lga --rmsd-metric direct`.
A CUDA block processes each batch of feasible CSA offers in order, updating its
bank after each decision. For LGA, it greedily prunes the energy-ordered candidate
archive. The host updates the corresponding pose objects from the returned slot
indices and still controls parent selection, mutation, crossover, per-proposal
budgets and rounds. The existing `search_execution` records the host controller,
and `population_diversity=cuda-direct-f64` identifies the optional operation.
The device workspace estimate includes XYZ, ranks, slot and decision buffers.

For resident CSA on 64-bit Linux, use `dock --backend cuda --search-strategy csa
--optimizer opt00 --init-sampler halton --rmsd-metric direct --resident-csa`.
This path accepts Vina and Vinardo. Each seed uses an independent bank and
shares the receptor grid. The caller can also pass explicit prepared poses
through the resident CUDA API. The CUDA stream runs
proposal generation, capped OPT-00, receipt settlement, pose reconstruction
and the direct-RMSD bank in order. The host checks bounded chunks and records
`search_execution=resident-csa`, `thread-per-pose` and the effective work
counters. The final feasible bank and the best search pose are tracked
separately. An unavailable device or invalid receipt fails the request.

For resident CUDA LGA on 64-bit Linux, use
`dock --backend cuda --search-strategy lga --optimizer opt00
--init-sampler halton --rmsd-metric direct --resident-lga`.
This path accepts Vina or Vinardo grid search for one prepared receptor and
ligand. The optimizer defaults to opt00. For multiple seeds, each seed owns
its Halton starts, population, archive, and work ledger. Seeds share the
receptor grid. Local search is selected with probability 0.25 and the other
poses get one value-only evaluation on the device. Search uses direct
receptor-frame RMSD and the existing optional CPU direct refinement stage.

The manifest records `search_execution=resident-lga`,
`rng_policy=pcg64-device-splitmix-v1`, the resolved thread-per-pose mapping,
and the count of search evaluations including a separate energy-only count.
The convergence and truncation counts in `effort` are `null` because the
resident receipt does not classify all local terminations. Failed multi-seed
rows keep the known effort and report whether it is exact or a lower bound.
A missing CUDA entry or invalid device receipt fails the selected path.

Resident LGA is experimental and opt-in. CUDA LGA uses the host controller
by default. In the 24-target development panel, resident LGA ran slower than
host-controlled CUDA LGA. Median paired prepared search
and selection took 3.24× as long on the RTX 4070 Ti SUPER and 7.48× as long on
the RTX 5070 Ti. [G04 measurements](workstreams/24-native-population-search-and-ensemble.md#g04-verification-2026-12-07)

### Screening device selection

CUDA execution requires a supported build, driver and device. Unavailable CUDA
terminates without CPU fallback. `screen --devices` requires CUDA and accepts
a comma-separated list of unique, non-negative integers. Pass either `--devices`
or `--device-ordinal`. One ordinal selects the
single-device path. Two or more visible ordinals default to deterministic static
shards. With `--device-schedule dynamic`, each available worker takes a bounded
window from the shared queue. Each worker owns its CUDA session, grid cache and
workspaces. Results retain original manifest order and device assignment.

Invalid arguments, manifest contents and output conflicts exit 2 before CUDA
discovery. A host budget below 1 MiB per selected device also exits 2. Missing
or unreadable manifests, CUDA discovery failure and invisible ordinals exit 1.
Discovery for multiple ordinals precedes overwrite invalidation. A completed
batch writes both batch files and exits 0 if every task completed or 1 if a
task failed. A fatal worker or batch-level error can exit 1 before the batch
manifest is written.
[Multi-device runtime](multi-device-runtime.md), [Screening tests](../crates/fd-cli/tests/screen_cli.rs)

The two-device CLI integration test passed on one Linux node with 2× RTX 5070 Ti
and one with 2× RTX 4070 Ti SUPER. The prepared Vina resident-MC benchmark
matched 32 tasks per arm in each of two repeats on each node. The median
one-device to two-device wall-time ratios for static scheduling were 1.74×
on the RTX 5070 Ti node and 1.72× on the RTX 4070 Ti SUPER node. Four-device
scaling, dynamic-schedule throughput, and this paired workload on other GPU
types remain unverified. The single-device CR-06 cooperative optimizer test
failed on the RTX 4070 Ti SUPER and reproduced on the same device.
[2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

<a id="experimental-cpu-cooperative-docking"></a>

### Experimental CPU and CUDA cooperative docking

Use `dock --policy-preset steric-cooperative-v1` on one prepared Vina pair.
The default independent search stays unchanged. For example, from the
repository root with a previously unused output directory, run

```sh
p=fixtures/pdb_complexes/3ptb
ferrumdock dock --backend cpu --scoring vina --optimizer opt00 \
  --receptor "$p/receptor.fdmol" --ligand "$p/ligand.fdmol" \
  --box-json "$p/box.json" --seed 42 --out-dir results/3ptb-cooperative \
  --policy-preset steric-cooperative-v1 --search-evaluation-budget 4096
```

The preset fixes 16 walkers, random starts and receptor-frame direct RMSD.
Use `--seed` for one run. Omit `--mc-steps`. The total evaluation cap must be
at least 37 to leave two exploration evaluations per walker after reserving
15% (rounded down) for hard promotion. Each slot starts with two thirds of
its exploration quota rounded down. The local limit still accepts
`--local-evals`. Screening, multi-seed, ensemble, multi-pocket,
restraints, preconditioning, direct refinement and Parquet output are
unsupported with this preset.

#### Single-device cooperative CUDA docking

For the same prepared pair use `--backend cuda --device-ordinal 0` in
place of `--backend cpu`, with a fresh output directory. The preset
selects resident exploration. Omit `--resident-mc`. The cap must be
below 4,294,967,295. Device or memory admission failures stop the run.
The CUDA route uses FP32 and separate device and host random streams.
Do not expect identical CPU and GPU trajectories at the same seed.

`steric_cooperative.resident_epochs` records the estimated resident
payload, interval launches, interval transfer bytes, synchronized
checkpoint upload and hard-solve batches (including fresh starts).
Observation bytes are included in interval readback. The figures exclude
grid construction, initial uploads and transfers inside the hard solver.
They do not measure peak VRAM or all process traffic. The recorded
`search-box-v1` grid projects onto the physical search box. The standard
independent resident path keeps its existing grid convention.

For controlled benchmarks only, `--benchmark-steric-control` selects
one of two controls based on the requested search. Both require CUDA,
a single seed, 16 walkers and an explicit evaluation cap.
For `--resident-mc` the control projects Vina evaluation onto the
physical box (`objective.steric_control = projected-mc`).
For the cooperative preset it submits promotions individually
(`serial-promotion`). The default cooperative path groups independent
solves. Both controls use `objective.grid_projection = search-box-v1`
and have separate configuration hashes. Do not compare a legacy lattice
run against either as if their numerical configurations were identical.

In `manifest.json`, `configuration.search_strategy` and
`configuration.search_execution` identify the preset. The
`mc_steps_per_chain` value is the evaluation cap divided by 16 rounded up.
It sets the controller's aggregate proposal ceiling. Actual per-slot work
varies with solver cost. The optional `steric_cooperative` object records
initialization, mutation, fresh restart and both promotion charges. These
five counts sum to `effort.total_evaluations`. Each evaluation computes
energy and gradient jointly. The failed-solve count overlaps these charges.
Fresh restart attempts count toward `mc_proposals_completed`. The receipt
separates mutation decisions from fresh restarts. Each group records
accepted or installed poses, rejections and local failures. Installing a
bank donor costs no evaluations. The hard archive entry count precedes
final clustering.

For benchmarks, add `--audit-steric-lineage` to a single-seed CPU or CUDA
`steric-cooperative-v1` run. Other modes reject this private switch.
Each eligible hard candidate produces one stderr line beginning with
`FD_STERIC_LINEAGE`, a tab and a version 1 JSON object. The record gives
the seed, ligand RNG key, candidate, chain, slot, proposal, original walker,
event, source, epoch and restart and promotion generations. The
`search_objective` uses the hard evaluator (`current_level` 0), even when
the independent ancestor came from a softer `source_level`. Preserve the
64-bit integer IDs when reading the records.

Use the trace only after a successful command. Match it to the enclosing
run manifest, check the row count against `hard_archive_entries` and join
to `scores.tsv` by `candidate_id`. Observation precedes final clustering
and can include rejected proposals. A new root has a null `parent_id`.
An unobserved root or a soft parent can be referenced without its own row.
The lineage switch alone emits no coordinates. Add the private
`--audit-steric-hard-poses` switch alongside `--audit-steric-lineage` to
record the ordered heavy-atom serials and coordinates of each eligible
hard candidate, including those omitted by final selection. Keep stderr
private when requesting this [coordinate trace](search-and-pose-spec.md#steric-cooperative-v1).
Invalid trace data or a write error fails the command before result
publication. The controller counts
the work internally, but the failed command produces no completed manifest.
See the [search contract](search-and-pose-spec.md#steric-cooperative-v1).

### Steric replica-exchange benchmark

The CPU FP64 `search_policy_bench` example accepts `rebh_r2_noswap`
and `rebh_r2_swap`. Both use four independent four-slot ladders at
1.2 kcal/mol and steric weights [1.0, 0.8, 0.6, 0.4].
The swap arm tries alternating adjacent pairs after every eight complete
proposal rounds. It charges each destination evaluation as one joint call
to the destination slot and commits both walkers only after both evaluations
succeed and the pair is accepted.

Selecting either R2 arm uses JSONL schema `fd-search-policy-cpu-v3` and
reserves 15% of every selected arm's evaluation cap for reference local
solves. The remaining quota belongs to search. The common collector ranks
geometry-checked hard local outcomes and hard promotions. Soft candidates
are retained in per-slot queues of up to two distinct poses per exchange
epoch. Promotion visits slots round-robin and orders each slot's queue by
soft objective and candidate ID. Control arms refine from their existing
local-solve cohorts using the same reserve and local solver. The optional
time limit covers both stages and may leave the reference reserve unused.

The fixture records extra grid build time and storage. Run diagnostics
record search, cross-evaluation and promotion work, including source-slot
promotion counts, unused quota and skip reasons. The analyzer accepts this
schema alongside the existing CPU benchmark schemas.
[Search comparison protocol](../benchmarks/search_policy_protocol.md)

### Support boundaries

Docking uses analytic pair terms. Upstream Vina spline tables and full
Vina/GNINA parity remain open. AD4 and the seven composable custom terms
are CPU pair references. The standalone latency runner compares prepared
single complexes, and the FD-010 report uses the single-device per-ligand path.
The geometry metric is a library reference. Mixed-ligand CUDA MC is available in screen.
Model selection, trained weights, multi-complex matched-quality parity for
opt-in `--resident-mc` and mixed-ligand search, and FD-013 release
qualification remain open. [External latency runner](external-benchmark-runner.md),
[Heterogeneous packing](device-resident-search-next.md),
[Geometry reference](geometry-aware-optimizer.md), [Verified environments](release-checklist.md)

## 2. Proposed command responsibilities

Molecular commands consume explicit prepared inputs. The current format is
`fdmol-v1` with a paired PDBQT. Preparation adapters are responsible for
declaring their toolkit, version, options and output mapping. The proposed
prepared-input contract describes the requirements for future formats and
operations. [Prepared-input specification](prepared-input-spec.md)

| Proposed operation | Inputs | Outputs and acceptance boundary |
| --- | --- | --- |
| `validate` | A prepared molecule and its declared source/mapping data | Complete diagnostics; no inferred repair unless a named preparation operation was explicitly selected |
| `score` | One prepared receptor, ligand pose, scorer profile and box if relevant | Named score components and the exact reporting/reference convention |
| `minimize` | Prepared complex and starting poses; optimizer and evaluation budget | Accepted final poses, objective values, termination and evaluation counts |
| `benchmark` | A versioned workload manifest and explicit comparator configuration | Raw per-case records and aggregate report; no automatic dataset download |

Flag syntax and serialization for these operations remain open. The current
`inspect-prepared` and `score-complex` commands cover prepared-input validation
and identity-pose scoring respectively.

### Configuration rules

`dock` takes explicit CLI options and uses built-in defaults for optional
settings. `screen` takes an explicit manifest and lets task-level options
override batch defaults as described above. General configuration-file support
remains proposed. For that interface, explicit CLI options would override the
explicitly loaded configuration, which would override versioned defaults.
Record effective values and their origins. Reject unknown keys, contradictory
modes, repeated flags, incompatible scorer/optimizer combinations and ambiguous
units.

Validate finite box dimensions, positive grid spacing, nonzero work limits,
supported type/profile versions and checked integer sizes before allocation.
Separate local iteration/evaluation limits, search steps, chain count, retained
candidate count and wall-clock limits. They are not interchangeable measures
of search effort. A named mode such as "fast" must resolve to recorded values.

The effective backend must be explicit. A requested CUDA operation either runs
the validated CUDA implementation or fails; it cannot silently become a CPU
reference demonstration. Record logical device selection and the observed device
identity separately. GPU visibility settings can change ordinal numbering.

The first implementation need not support every combination of scorer, optimizer,
line search and precision. Publish a capability matrix and reject unsupported
combinations before work starts. Selecting a scorer without gradients cannot
enable gradient-based minimization merely by negating its output.

## 3. Proposed run lifecycle

The logical states are `planned`, `validated`, `running`, and one terminal state:
`completed`, `partial`, `cancelled`, or `failed`. This is a proposed artifact
contract, not an existing runtime state machine.

- `planned`: configuration is resolved; no docking result exists.
- `validated`: required input, chemistry and capacity checks passed.
- `running`: selected work started; outputs may still be provisional.
- `completed`: every selected task has a terminal successful outcome under the
  declared completion policy, and final artifacts are complete.
- `partial`: explicitly permitted batch continuation produced both completed
  and unsuccessful tasks, or an explicit early-stop/deadline policy returned a
  usable subset before all requested effort completed. Normal exhaustion of a
  declared search budget can be `completed` under its stated policy.
- `cancelled`: the caller requested cancellation; any saved poses are labeled
  partial and must not be counted as completed search effort.
- `failed`: the requested result could not be produced; diagnostics remain.

Numerical local convergence and successful docking execution are different
attributes. A search can finish its declared budget without every local solve
converging. Conversely, one locally converged pose does not mean that the global
search finished or that a scientifically correct binding pose was found.

For batches, a task ID must identify the receptor, ligand, preparation variant,
replicate/seed and requested configuration. Human-readable ligand names alone
are not unique IDs. Duplicate task IDs are rejected before scheduling. Every
requested task has a result row, including preparation failures and cancellations.

## 4. Result and manifest fields

The following is the proposed minimum semantic contract. Actual fields in the
versioned manifests are defined by their writers. The benchmark protocol
defines scientific timing and reporting requirements. [Docking manifest](../crates/fd-cli/src/manifest.rs),
[screening manifest](../crates/fd-cli/src/screen.rs), [benchmark protocol](benchmarks.md)

| Object | Required information |
| --- | --- |
| Run identity | Schema/version, run ID, start/end time, status, effective configuration hash |
| Code/build | Repository commit, dirty state, compiler/toolchain, build profile, math flags, backend version |
| Inputs | Content hashes, task/complex IDs, prepared-schema version, source files, preparation provenance and atom maps |
| Objective | Scorer/profile version, parameters, units, cutoff/boundary policy, grid key and reporting convention |
| Geometry | Coordinate frame, anchor/rotation convention, active torsions, raw TORSDOF and effective reporting torsions |
| Work | Requested/completed chains and steps, seeds/RNG version, local budgets, actual evaluation counts and total compute spent including abandoned attempts |
| Attempt | Attempt ID, previous/parent attempt if any, retry/restart policy, reused state and per-attempt work/status |
| Execution | Observed device/driver/toolkit, precision, batch/stream policy, memory and timing boundaries |
| Task result | Status, retained pose count, failure/termination codes, valid candidate IDs and raw score components |
| Pose | Stable input mapping, coordinates, candidate lineage, rank keys, raw objective and named reported scores |
| Artifacts | Relative paths, formats, checksums and completion state |

Distinguish `requested`, `observed`, and `unavailable` measurements. Do not fill
missing hardware or profiling fields with guessed values. JSON serialization
must reject NaN/Infinity; an unavailable score can be `null` with a reason,
and a failed pose must not be ranked as if zero were a measured energy.

Record all meaningful score components separately: receptor–ligand interaction,
ligand internal contribution, internal reference, box/constraint penalties,
conformational correction and reported score. Ranking direction and units travel
with each score.

### Build receipt

A run manifest (`fd-dock-run-v1`) has a `build` object, `fd-build-receipt-v1`,
that identifies the host binary. It does not enter `config_sha256` or
`run_id`. Unknown values are `null`.
[Receipt writer](../crates/fd-cli/src/manifest/build_receipt.rs),
[build script](../crates/fd-cli/build.rs)

| Field | Meaning |
| --- | --- |
| `executable_sha256` | SHA-256 of the file behind `/proc/self/exe`. This is the authoritative binary identity. |
| `build_id` | SHA-256 over the source, compiler, target, profile and numeric-flag fields below. It excludes `source_revision`, `source_dirty` and `executable_sha256`. |
| `source_sha256` | Workspace `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, the six crates' manifests, sources, data and build scripts, the three device ABI modules compiled into the host (`ad4_abi.rs`, `neighbor_abi.rs` and `vina127_abi.rs` in `device/fd-cuda-kernels/src`), and the bundled PTX. No other device source is covered. |
| `source_revision`, `source_dirty` | Labels the packager supplies through `FD_BUILD_REVISION` and `FD_PACKAGE_DIRTY`. The build checks their form, not their truth, and runs no Git command. |
| `rustc_vv_sha256` | SHA-256 of the complete `rustc -vV` output. It separates compilers that share a release string. |
| `rustc_release`, `rustc_commit_hash`, `llvm_version` | Fields copied from that output. The commit hash is `null` when rustc reports none or `unknown`. |
| `target`, `profile` | Cargo's `TARGET` and `PROFILE` for `fd-cli`. `PROFILE` is `debug` for dev and test builds and `release` for release builds and custom profiles that inherit it. |
| `numeric_flags_sha256` | SHA-256 of the effective `fd-cli` optimization level, its target features and Cargo's rustc flags without path remapping. |

`numeric_flags_sha256` covers only what Cargo reports to the `fd-cli` build
script. It includes an optimization-level override on `fd-cli` itself. It does
not cover LTO, codegen units, overflow checks, debug assertions or the profile
overrides of other crates, such as `package.fd-scoring.opt-level`.
`source_sha256` binds the text of the workspace `Cargo.toml`, not which profile
applied. Dev and test builds of one source can therefore share a `build_id`
although the test profile optimizes the numerical crates. Profile settings
supplied through Cargo configuration, `--config` or `CARGO_PROFILE_*` variables
can also leave it unchanged. Equal build IDs do not prove equal binaries.
Compare `executable_sha256` for that.

`executable_sha256` is `null` when `/proc/self/exe` cannot be read. It names this
binary only when Linux executes the file directly. Started through an explicit
loader, such as `ld-linux-x86-64.so.2 ferrumdock`, the field holds the loader's
digest.

### Ferrum refinement artifacts

Historical. Ferrum refinement and direct CUDA S0 docking artifacts are no
longer produced, and `dock` no longer accepts a separate refinement scorer.
`--refine-direct` keeps its classical direct fields, and classical pose files
keep `search_objective`, `SEARCH_OBJ` and `FERRUMDOCK_SEARCH_OBJECTIVE`. Earlier
`fd-single-dock-parquet-preview-2` datasets are not readable
([migration limits](result-dataset.md#mixed-profile-cpu-rescore-preview)).

### Mixed-ligand CUDA screening

A single-device `screen --backend cuda` can pack different ligand layouts on
the same receptor grid in one host-controlled BFGS dispatch. The scheduler
chooses this path when the group's local solves would each use one CUDA thread
per pose and the packed descriptors and workspaces fit the existing device
reservation. Other groups use their compatible homogeneous batches or individual
solves. The host controller supplies the same per-task seeds and effort limits.
The batch manifest counts ragged launches. Each task's `cuda_execution`
identifies the kernel actually used.

For benchmarking and replay, `--cuda-mapping` pins the mapping policy and
For `dock --backend cuda --policy-preset steric-cooperative-v1` with an
explicit search evaluation budget, `--benchmark-steric-re8` selects a separate
`experimental-steric-cooperative-re8-v1` execution. One seed only; no lineage,
Parquet or serial promotion control. Alternating adjacent pairs exchange at
8-proposal boundaries within each epoch, continuing parity across the checkpoint.
Each eligible pair spends two joint evaluations, even on invalid destinations;
these are neither local solves nor new output candidates. The device retains
current walkers and the host sees hard candidates via local solves and hard
promotion only. Exchange launches and traffic are included in interval totals.

`screen --ordered-pair-gradients` selects the experimental four-warp
`ordered-pair-warp4-per-chain` kernel for ordinary CUDA `--resident-mc`
with explicit `--optimizer opt00`. With `--ragged-mc`, the mixed-ligand
entry instead uses `ragged-ordered-pair-warp-per-chain`: the same ordered
FP32 endpoint fold inside the pair loop, without the ordinary per-chain pair
staging buffer. This includes singleton tails. Do not combine either mode with
an `FD_CUDA_MC_WARPS_PER_BLOCK` override other than `4`. The option records
its own mapping and resume identity. It orders FP32 intramolecular gradient
additions within each tile; it does not guarantee identical output to the
atomic path. This is opt-in and does not change steric/exchange kernels.

`screen --backend cuda --resident-mc --optimizer opt01 --opt01-trial normalized-3`
selects the experimental resident L-BFGS comparison. Use `1`, `3`, `5` or `7`
for unmodified Armijo with that history, or prefix the number with `normalized-`
to set the first trial step to `max(initial_step / g, min_step)` only when
`g > 1`, where `g` is the initial chart gradient norm (translation in Å,
rotation and torsions in radians). This is not a per-coordinate displacement
bound. Both arms use four warps per block and atomic pair gradients via the
pooled launch path, including singleton tails. Compare `3` to `normalized-3`,
not to omitted `--opt01-trial`, which permits automatic dispatch and solo launches. Do not combine with ragged MC, ordered gradients or a warp override
other than `4`. Each setting has a distinct resume identity and task mapping;
batch configuration records `opt01_history` and `opt01_normalized_first_trial`.
Prefix either trial with `rechart-` (e.g. `--opt01-trial rechart-7` or
`rechart-normalized-7`) for a single conditional rotation-chart reset per
local solve. After an accepted update within 0.001 rad of the rotation
limit, if at least two evaluations and an iteration remain and the gradient
has not converged, compose the current rotation into the base quaternion.
Keep the translation and torsion coordinates, charge a fresh energy/gradient
evaluation, and clear the L-BFGS history. No new first-step normalization
is performed. `opt01_rechart` records the policy, not a reset count.
No change to tolerances, iteration/evaluation limits or defaults.

`screen --resident-streams 16|32|64|128` is an experimental per-owner
submission limit for non-ragged CUDA `--resident-mc`. The default cap is 16;
an explicit value must fit `--max-inflight` (default 4). Neither setting
reserves VRAM or overrides the device byte budget. `resident_stream_limit`
records the cap. `batches.peak_pending_chunks` counts submitted, not yet
collected handles for pooled waves, not simultaneous execution on the SMs.
`batches.peak_estimated_workspace_bytes` counts the largest active pooled
wave's workspace charge, including retained allocation slack, not grids,
CUDA context, or measured VRAM. Both peaks are maxima across owners, not
sums, and exclude the non-pooled singleton path. The explicit flag is part
of the resume identity.

`screen --dynamic-slots` is an experimental scheduling option for ordinary
CUDA `--resident-mc` (not `--ragged-mc`). Up to twice the stream limit (32
by default) can be staged within the inflight and device byte limits.
A completed stream can admit another staged group without
waiting for the remaining streams. The owner scans for a ready snapshot before
blocking on the oldest; it still synchronizes and validates each snapshot before
reading it. `batches.slot_refills` counts launches of staged replacement groups;
`batches.ready_bypasses` counts out-of-FIFO selections. These are neither
additional proposals nor counts of reused allocations. All staged slots stay
charged through the wave. No new input is fetched mid-wave.

For ordinary `screen` inputs, consecutive preparations on one worker can share
an immutable receptor while a previous task still holds it. The loader rereads
both files and checks the actual manifest and PDBQT digests before reuse. A
path or declared digest alone never qualifies. Each task still carries a full
receptor memory charge. This does not retain idle receptors, share CUDA handles,
or change grid cache statistics. Parquet capture uses separate snapshots.

`screen --reuse-workspaces` is an experimental CUDA `--resident-mc` option
for non-ragged MC. It retains settled stream allocations across dispatches on
one owner, reuploads ligand descriptors and reseeds every chain. A larger
slot retains its original byte charge against both group and device limits.
`batches.workspace_reuses` counts successful rebindings, not faster launches.
The 248-input sorted pilot did not demonstrate a speedup.

`--ragged-mc` forces the mixed-layout dispatch. Combining `--ragged-mc` with
`--resident-mc` keeps the RNG, current and best poses, and effort counters on
the GPU. That controller uses a different RNG stream. It supports BFGS and
L-BFGS with one warp per chain. The device comparison tests exercise the
automatic and explicit paths against independent runs on CUDA hardware.
[Screening tests](../crates/fd-cli/tests/screen_cli.rs)

### Docking and screening output layout

A completed grid `dock` run writes its pose files and score table before
publishing `manifest.json` with status `completed`. When the search produces no feasible
pose, it writes a header-only `scores.tsv` and a `no_valid_pose` manifest, then
exits 1. `screen` uses the same run layout for completed tasks and records all
terminal task outcomes in the batch summary and manifest. A task with
`evaluations_complete: false` reports the observed lower bound in
`total_evaluations` after a CUDA failure. The batch summary counts these tasks
in `tasks_with_unknown_evaluations`.

SDF output must use an authoritative chemical graph and reversible atom map.
Coordinates and AD labels alone do not recover bond order or missing hydrogens.
If that graph is unavailable, fail the requested SDF output rather than inventing
bond orders. Preserve original stereochemistry and explain whether hydrogens are
retained, transformed or reconstructed under a recorded preparation rule.

Requested pose count is a maximum, not permission to duplicate candidates to
fill a file. Fewer distinct valid poses must be reported honestly. An empty set
is an explicit `no_valid_pose` outcome, not a successful empty scientific result.

## 5. Failure, cancellation, and output integrity

`screen` validates batch configuration and task identifiers before scheduling.
It records task-level failures and continues processing other tasks. Batch-level
errors can prevent publication of the summary and manifest.

Write into temporary paths in the destination filesystem. Finalize pose files
and their hashes before publishing the completed manifest. A final manifest is
the completion marker; atomic rename of one file does not make a multi-file run
transactional. Protect existing output by default and require an explicit
overwrite policy. Validate output paths derived from task IDs rather than using
raw molecule names as paths.

On cancellation or asynchronous GPU failure, do not free buffers still in use.
The runtime must reach a defined completion/cleanup boundary before publishing
partial results; see [cuda-backend-spec.md](cuda-backend-spec.md). A previously
accepted, validated pose may be saved with its real completed-work counters.
Do not relabel a rejected trial or unfinished buffer as a final pose.

### Resumable screening and independent Slurm shards

Pass `--resume` on the initial `screen` invocation to create a journaled run,
and repeat the same effective request and output root to recover it. The
journal binds the running executable, kernel identity and settings when
using CUDA, task order and IDs, prepared manifest and companion PDBQT bytes,
box inputs, and effective screen settings. Keep source inputs available and
stable. A verified, committed terminal task is reused, including an
unsuccessful task. `--overwrite` applies to legacy runs and cannot replace a
journaled run. Start a new output root to retry a committed failure.

The experimental scheduling flag `--verify-overlap N` overlaps the first
input verification with search. Like `--max-inflight` (default 4), it is
not listed in public help. Use `--resume --ligand-library DIR`, a common receptor path, one
device and `1 <= N < --max-inflight <= 32`; no shards or `--prep-prefetch`.
For example, `--max-inflight 32 --verify-overlap 16` shares 32 credits
between lookahead and the owner, not 48. The worker records a durable intent
before rereading and hashing pinned inputs. The owner prepares and verifies
again. Use the same overlap setting on resume. Unpinnable inputs can prevent
startup before any task runs.

In this mode `--host-budget-mib` covers estimated admitted payloads, staging,
reserved output and worker scratch (largest packed row plus 1 MiB). The
startup minimum excludes actual prepared payload size; oversized tasks can
still fail admission and become terminal. This is not a process RSS limit:
owner preparation, grids, indexes, allocator and writer overhead are separate.

`journal.jsonl` contains a hash-chained header, task attempt intents,
observed evaluation counts, sealed terminal records with artifact SHA-256
digests, commits, and a final batch record. An interrupted task receives a
new attempt number and restarts from the request's declared seed and effort.
A prior attempt without observed work has unknown effort. An observation
after search preserves its count and marks refinement unknown until the
completed observation is durable. The journal captures task-level restart
and contains no saved Monte Carlo chain, optimizer or RNG state.

For file output, `--dump-empirical-pool` adds `empirical_pool.json` to
**completed** tasks' required artifact set. Empirical ranking is not
supported by canonical `--result-schema v1`. A missing or changed pool
fails verification. Failed/no-pose tasks do not
require a pool. Earlier journals without the `empirical_pool` header flag
do not authenticate this file; they cannot be upgraded by adding it to the
directory. Use a fresh output root for the new build.

With `--result-db`, use the [single checkpoint and database publication
protocol](#compressed-screen-results) instead of task directories. Physical
row order and file hashes can differ across independent runs and restarts.
For ordinary file output, each task writes to its own staging directory. The coordinator syncs and
seals the artifact set, atomically publishes the directory without
replacement, then appends and syncs the commit before acknowledging the
writer. An uncommitted published directory is verified and moved out of the
result path before a fresh attempt. The terminal batch manifest is
published after the batch summary and carries the journal prefix length
and digest. On exact recovery of an unfinished run, an unterminated tail is
archived under `.screen-journal` before appending to the verified prefix.
Complete corrupt records, mismatched artifact digests, and missing committed
artifacts cause execution failure. Batch summary and manifest rows remain
in manifest order. After partial recovery, batch phase totals, including
bucket telemetry, include all terminal rows. Wall time, throughput, the
top-level grid-cache and batch counters, and `grid_build_failed_ms_total`
describe the current invocation only. Work an interrupted attempt observed
stays in the attempt journal, apart from terminal evaluation totals, and
a prior attempt with unknown effort leaves the combined spend unknown.

During `screen`, a regular CUDA receptor grid load can retry once on a
`cuMemAlloc_v2` out-of-memory error (driver code 2). The owner keeps the
same grid reservation, pauses new resident dispatch and grid loads, drains
active workspaces and releases idle allocations before retrying. It may
also evict one idle cached grid if the cache and reservation ledgers agree,
no prepared task needs it, and neither a pin nor another handle retains it.
This is counted as a grid eviction. With no active work the retry is
immediate, even if there was nothing to reclaim: it can still recover a
transient allocation failure. The counter records a retry, not a successful
reclaim. No new task attempt is created; a resume intent may already exist
before dispatch. The optional `batches.grid_oom_exact_retries` counts these retries
in this invocation and is omitted when zero. `grid_build_failed_ms_total`
includes failed tries even when the retry succeeds; `grid_cache.build_failures`
counts only failed loads after any retry. This does not retry launch or
synchronization errors, cooperative grids or box-clamped steric grids.

Linux local filesystem support uses an exclusive advisory root lock,
`renameat2(RENAME_NOREPLACE)`, file sync and directory sync. Process-loss
tests exercise commit boundaries. Power-loss and production shared
filesystem behavior remain unqualified.

For an independently launched Slurm array, each process uses the full
manifest, its own output root, and explicit zero-based numbering
`--shard-index I --shard-count N`. The index receives ordinals for which
`ordinal % N == I`. Shard flags enable journaled recovery. Use the same
effective settings on each shard, including the resolved CPU thread budget.

```sh
ferrumdock screen --manifest tasks.json --out-dir shard-0 --shard-index 0 --shard-count 2
ferrumdock screen --manifest tasks.json --out-dir shard-1 --shard-index 1 --shard-count 2
ferrumdock screen --merge-shards shard-1,shard-0 --out-dir reconciled
```

The offline merge verifies finalized journals, artifact hashes, compatible
parent requests, exact partition membership and unique task IDs. It publishes
`task_ledger.jsonl` atomically into an empty destination in original manifest
order. Each row includes its source run and shard, attempt history and artifact
hashes. Artifacts remain at their shard roots. The merge accepts shard paths in
any order and returns exit 1 after publishing a complete ledger containing
unsuccessful tasks.

The current 0/1/2 allocation uses exit 1 for a screening result with any
unsuccessful task. A distinct partial-result exit code remains a design option.

## 6. Completion tests for this contract

FD-008 must verify effective configuration precedence, malformed/unknown keys,
explicit backend failures, stable atom mapping in output, correct score metadata,
zero-valid-pose behavior, overwrite protection, interruption during output and
manifest/artifact consistency. FD-010 adds mixed success/failure batches and
per-task restart/identity checks if retries are supported.

A fresh checkout should reproduce the documented small prepared-input example
on a declared supported environment. Examples must say whether they are synthetic
numerical fixtures, prepared molecular fixtures or empirical benchmark data.
