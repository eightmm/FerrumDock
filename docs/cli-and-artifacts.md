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
| `atom-types` | Lists raw AutoDock labels and explicit Vina XS parameters separately. | Type tables on stdout. |
| `inspect-pdbqt PATH` | Validates atom records and serial uniqueness. Rejects `MODEL` containers and skips topology records. | Atom counts and charge summary on stdout. |
| `inspect-prepared PATH` | Imports an `fdmol-v1` manifest and its PDBQT, validating the declared graph, torsion tree and provenance. | Molecule and atom-map diagnostics with assigned XS types on stdout. |
| `inspect-input PATH` | Inspects PDB, PDBQT, SDF (V2000/V3000), mmCIF (`_atom_site`) or single-frame XYZ. Applies the selected inspection policy where applicable. | Text or `--json` diagnostics on stdout. |
| `prepare-input` | Runs an explicitly selected external adapter and validates its prepared output for the requested receptor or ligand role. | `molecule.fdmol` (`fdmol-v1`) and its referenced PDBQT in `--out-dir`. Text or `--json` provenance and cache key on stdout. |
| `prepare-ligand-native` | Prepares one ligand in Rust from a supported 3D SDF record, 2D SDF record or SMILES string. | `ligand.fdmol` (`fdmol-v1`), `ligand.pdbqt` and `preparation.json` (`ferrumdock-native-ligand-preparation-v1`) in `--out-dir`. |
| `score-complex` | Scores a prepared input pose. [`--native`](workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype) exposes the narrow native chemistry prototype. Vina and Vinardo support direct and grid evaluation on CPU and CUDA. AD4 supports CPU direct, CPU grid (including imported AutoGrid maps), and CUDA direct. Experimental FerrumScore supports S0 on CPU and CUDA direct, and partial S1 on CPU direct with declared features. S2 adds CPU direct stacking, cation–π and halogen bonding with declared features and a supplied parameter file. | Score components and scoring metadata on stdout. |
| `minimize` | Locally optimizes the input pose using Vina or Vinardo on CPU direct/grid or CUDA grid with opt00–opt03. CPU direct also supports AD4 and experimental FerrumScore S0/S1/S2 with opt00. | `poses.pdbqt`, `poses.sdf` and `manifest.json` (`fd-minimize-v1` for Vina/Vinardo or `fd-minimize-direct-v1` for AD4/FerrumScore) in a new run directory. |
| `plan` | Validates a design-only docking configuration as a dry run. | Plan on stdout. |
| `score-pair` | Evaluates one CPU reference pair using manual radii/features, explicit XS types, or explicit AD4 types with `--ad4`. | Pair energy and derivatives on stdout. |
| `demo` | Runs CPU BFGS on a synthetic quadratic. | Solution, evaluation counts and termination on stdout. |
| `dock` | Runs single- or multi-seed Monte Carlo grid search on CPU or CUDA. Also supports [direct CUDA FerrumScore S0 docking](#direct-cuda-ferrumscore-s0-docking) with one seed and opt00. Experimental external double-ensemble mode accepts receptor and ligand `fdensemble-v1` manifests. | Pose files, score table and versioned manifest for prepared-complex runs. Double-ensemble runs write `fd-dock-ensemble-v1` with selected ligand poses and matched receptor snapshots. |
| `screen` | Streams a JSON task manifest (`fd-screen-manifest-v1`) through CPU or CUDA docking with receptor-grid caching and optional CUDA sharding. `--resume` enables durable task commits. | Docking artifacts under `--out-dir/tasks/<task_id>/` as available, plus `batch_summary.tsv` and `batch_manifest.json` (`fd-screen-batch-v1`) in `--out-dir`. |

### Inputs, execution and exit codes

- `inspect-input` reports unresolved preparation-policy choices with exit 2.
  XYZ reports `inspected-only` and skips preparation policy enforcement.
  Inspection writes no prepared files. `prepare-input` uses
  `fd_chem::prep_adapter` and invokes `<exe> <args...> <input> <output dir>`
  directly. The CLI requires valid output of the requested role and matching
  source non-hydrogen element sequence for PDB, mmCIF, SDF or XYZ. It rejects
  multi-model, alternate-location and multi-record inputs. The adapter owns
  chemistry decisions.
  The standalone `tools/prepare_input.py` takes a different CLI and validates
  its results with `inspect-prepared`. [Standalone bridge](raw-preparation-bridge.md)
- `score-complex --native --receptor GLYCINE.pdb --ligand LIGAND.sdf`
  opts into fixed-pose CPU direct Vina/Vinardo scoring. It accepts an
  explicit-H zwitterionic glycine PDB and a single neutral, acyclic
  explicit-H 3D SDF record with only C, O and H and single bonds.
  The result includes the source digests and preparation and torsion policy IDs.
  An unsupported source or scoring request exits 2.
  [Native prototype scope](workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype)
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
  separately in `manifest.json`.
  Prepared-complex `dock` accepts `--refine-scoring ferrum-s0|ferrum-s1|ferrum-s2`
  with `--refine-direct rescore` or `minimize`. All three use CPU FP64 direct
  evaluation on the retained search poses. S0 uses its fixed physical terms.
  S1 requires `--ferrum-features PATH` with a `fd-ferrum-features-v1` declaration.
  S2 requires graph-bound `fd-ferrum-features-v2` features and an explicit
  `--ferrum-s2-parameters PATH` file. These refinement options apply to Vina
  or Vinardo grid search.
  [S2 feature and parameter contracts](ferrumscore-effdock.md#declared-s2-cpu-reference)
  Feasible refined poses rank by their Ferrum physical energy
  (`intermolecular + intramolecular`). The direct optimization objective
  adds the box penalty. Ferrum reporting applies no torsional divisor or
  intraligand reference subtraction.
  [Ferrum refinement artifact fields](#ferrum-refinement-artifacts)
  `search_rank` and `search_rmsd_from_search_best_angstrom` describe the search
  archive, and `rank` and `rmsd_from_best` describe the written refined poses.
  Both use the requested receptor-frame heavy-atom RMSD metric.
  `refinement_rmsd_delta_angstrom` measures the same pose before and after
  refinement in direct atom order. All direct evaluations, including failed
  trials and the final pose check, count toward `direct_refine_evaluations`.
  Multi-seed docking pools the same Ferrum energy across seeds and records both
  profile identities. Double-ensemble ranking uses its own comparison
  contract. Single-seed CPU Vina or Vinardo grid search can publish mixed-profile
  Parquet with Ferrum S0 rescore, without `--refine-top-k` or
  `--restraints-json`. Metal-containing inputs are unsupported.
  [Mixed-profile Parquet preview](result-dataset.md#mixed-profile-cpu-rescore-preview)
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
  threads per pose with `opt00` or `opt01`. Auto considers thread mapping for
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
  `--num-modes` poses of all completed seeds, ranked by the seed-independent interaction energy (inter + intra; `pooled_reported_score` re-references it to the pooled best pose, while `seed_reported_score` is each seed's own score, relative to that seed's best pose, and not comparable across seeds) and kept
  only if separated by that RMSD cutoff under the run's `--rmsd-metric`
  (`ensemble_rank`, `seed`, `seed_rank`, `pooled_reported_score`,
  `seed_reported_score`, `rmsd_from_ensemble_best`, `out_dir`). Existing fields and `runs` are unchanged.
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
- `prepare-input` publishes only to new paths.

#### Private resident MC audit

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

```sh
ferrumdock dock --backend cuda --scoring ferrum-s0 \
  --receptor receptor.fdmol --ligand ligand.fdmol --box-json box.json \
  --out-dir ferrum-docked --seed 42
```

Use an explicit box with `--box-json PATH` or both `--center X,Y,Z` and
`--size X,Y,Z`. By default the host runs Monte Carlo from one seed (default `0`) and
sends same-system cohorts of up to 32 equal-budget poses to CUDA for native
opt00 (BFGS/Armijo) local optimization. The selected device defaults to
ordinal `0`. Optional effort controls are `--exhaustiveness` (chains, default
`8`), `--mc-steps N|auto`, `--local-evals N|auto` and `--num-modes` (default
`9`). The auto budgets use the formulas above. The route also accepts
`--search-strategy mc` and `--optimizer opt00`. Other search strategies,
multi-seed flags and refinement options are rejected with exit `2`. An
unavailable CUDA driver or device fails with exit `1`.

Add `--resident-mc` to run initialization, proposals, opt00 solves, emitted-pose
replay, Metropolis acceptance and candidate selection on the selected GPU.
Both controllers use the same seed and chain identities, local evaluation
caps, feasibility tolerance and direct heavy-atom RMSD selection. Resident
MC requires a validated fragment tree (up to 64 torsions) and sufficient free
device memory for the chains, replay rows and candidate bank. A failed
resident request returns an error without switching controllers or reducing
the requested effort. Direct CUDA docking accepts the prepared S0 profile.
S1/S2 interaction terms and unsupported elements, including retained metals,
are outside its admitted chemistry.

Direct S0 evaluates intermolecular repulsive and attractive Lennard-Jones
terms, an intermolecular steric barrier, and intraligand repulsive and
attractive Lennard-Jones terms. The box penalty contributes to the search
objective. Each native solve counts its joint value and gradient evaluations
against `--local-evals`. A separate value-only CUDA replay of the emitted pose, when
an initial score is available, has its own reserved evaluation and counter.
[FerrumScore S0 CUDA artifacts](#ferrumscore-s0-cuda-docking-artifacts),
[CUDA implementation and live checks](workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence)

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
pose. CUDA minimization uses the grid mode for both profiles. CUDA direct AD4 returns four weighted inter- and intramolecular terms and per-site gradients. The CLI reports intermolecular energy plus the torsional entropy correction and lists intramolecular energy separately. CUDA direct FerrumScore S0 reports its five physical components. Both kernels use FP32 pair arithmetic and FP64 host component sums. Unsupported CUDA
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

#### CPU direct FerrumScore S2

The experimental `ferrum-s2` profile evaluates S1 plus aromatic stacking,
cation–π and C–halogen···acceptor interactions on a prepared pose. Supply a
versioned feature declaration and a fixed parameter file on every invocation.

```sh
ferrumdock score-complex --receptor receptor.fdmol --ligand ligand.fdmol \
  --mode direct --backend cpu --scoring ferrum-s2 --ferrum-features features.json \
  --ferrum-s2-parameters parameters.json
ferrumdock minimize --receptor receptor.fdmol --ligand ligand.fdmol \
  --mode direct --backend cpu --scoring ferrum-s2 --ferrum-features features.json \
  --ferrum-s2-parameters parameters.json --out-dir minimized
```

`score-complex` emits one JSON object by default. `--format tsv` emits a
header and one row. Both carry the prepared input hashes, full molecule identities and exact-byte SHA-256
of each supplied file, profile ID, S1 subtotal, component energies and total.
Minimization records each component at the initial and final poses in its
manifest. Output units are empirical kcal/mol and lower is better. The
profile has no built-in production parameter set. See the [S2 file contracts,
formulas and parameter provenance](ferrumscore-effdock.md#declared-s2-cpu-reference).

#### Direct AD4 and FerrumScore minimization

`ferrumdock minimize --scoring ad4 --receptor receptor.fdmol --ligand ligand.fdmol --out-dir minimized`
runs CPU FP64 opt00 from the supplied coordinates. The same command accepts
`ferrum-s0` and `ferrum-s1`; S1 requires the declared feature file used by
`score-complex --ferrum-features`. The initial joint value and gradient count
toward `--local-evals`. The result keeps the optimizer's accepted pose and
records whether it converged, exhausted its budget or stopped its line search.

The output includes `poses.pdbqt`, `poses.sdf` and `manifest.json` with
schema `fd-minimize-direct-v1`. The manifest distinguishes the optimized
search objective (with a box penalty) from AD4 intermolecular plus torsional
energy or the Ferrum physical/interaction score. It records the profile's own
terms, the initial and final score, the feature-file digest for S1/S2, the parameter-file digest for S2, work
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

#### Native ligand preparation

`ferrumdock prepare-ligand-native` requires `--out-dir DIR` and one input.
Use `--sdf PATH` for one 3D record, with `--sdf-version v2000|v3000` to
override format detection. Use `--sdf PATH --2d` or `--smiles TEXT` to embed
one conformer. `--seed N` controls embedding and defaults to 0. For 3D SDF,
`--hydrogens keep` is the default and `--hydrogens complete` adds missing
hydrogens within the supported valence rules. Use `--overwrite` to replace
existing output files. The command validates the prepared ligand by reloading
`ligand.fdmol` and its referenced `ligand.pdbqt`.
[Native ligand scope](workstreams/29a-native-ligand-preparation.md),
[Embedding scope](workstreams/29c-native-distance-geometry.md#native-library-implementation)

The PDBQT export rounds each coordinate to three decimal places in Å and
each partial charge to three decimal places in elementary charge units.
Atom records follow torsion-tree traversal, starting with `ROOT` and
continuing through nested `BRANCH` blocks. Serials are one-based indices in
prepared atom order. Use serials to identify atoms across the artifacts.
The `preparation.json` sidecar records the source kind and digest, preparation
options, charge model, atom and torsion counts, native and written partial
charge sums, and SHA-256 digests of both ligand files.

`--scoring` selects `vina` (default), `vinardo` or `ad4`. Native AD4 export
requires the validated `RdkitGasteiger12V1` charge domain and rejects
`ApproximateSigmaV1` charges. Vina and Vinardo exports with approximate charges
carry a charge-domain `REMARK` in the PDBQT bytes covered by the `fdmol-v1`
input digest. AD4 scoring rejects such an input using the PDBQT marker, even
when `preparation.json` is absent.
[Partial-charge reference and AD4 scope](workstreams/29a-native-ligand-preparation.md#partial-charge-reference-and-ad4-scope)

#### Prepared ligand conformers

`ferrumdock conformers --ligand-ensemble reference.fdensemble --out-dir generated`
samples torsions in one validated ligand member. Supply `generated/ligand.fdensemble`
to the existing ensemble docking command with a receptor ensemble in the same
frame and box. Use a new output directory. `--count` (default 8, maximum 32)
includes the reference. `--seed` defaults to 1.

The command preserves the reference PDBQT bytes, canonical atom map, state,
frame, preparation metadata and torsion tree. For each attempted candidate
it derives a separate random stream from the seed and attempt number, rotates
only declared torsions, then validates the coordinates at output precision.
It checks bond geometry, stereo, and the 0.5 Å nonbonded collision floor.
Retention requires at least 0.5 Å heavy-atom RMSD after proper rotational
alignment under every exact stereo-constrained graph permutation. Sampling
stops after eight attempts per requested additional member. The manifest
records the attempt, rejection, retained and shortfall counts. This procedure
samples starts for docking. It supplies no isolated force-field energy,
ring-pucker sampling, hydrogen addition or SMILES embedding.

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
source and atom map from `prepare_input.py`, uses seeded ETKDGv3 and MMFF94,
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

### FerrumScore S0 CUDA docking artifacts

The `fd-ferrum-s0-dock-v1` manifest is published last. It records
`backend: "cuda"`, `execution: "host-mc"` or `"resident-mc"`, `mode: "direct"`,
`optimizer: "opt00"`, `precision: "fp32"` and
`rank_by: "search_objective"`. It includes the scoring profile and units,
device and driver identity, PTX SHA-256, prepared molecule digests, box and
effective effort settings, initialization attempts and successful chains,
attempted and accepted proposals, and local optimizer iterations. It also
records the five physical term names and the FP64 geometry used for replay.
Fields include `joint_evaluations`, `replay_evaluations`, `search_seconds`, `stop_reason`
and artifact byte counts and SHA-256 hashes. Resident runs also report
`device_workspace_bytes` (planned allocation bytes) and `resident_stage_ms`
with upload, search-kernel, bank-kernel and download durations. The two
kernel timings use CUDA events on the owner stream. Upload includes allocation
and buffer initialization, and download covers receipt transfer to the host.

The `scores.tsv` columns in order are `rank`, `candidate_id`, `chain_id`,
`proposal_index`, `physical_kcal_mol`, `box_penalty` and
`search_objective`. The reported physical score sums intermolecular and
intramolecular S0 energy in kcal/mol. Ranking uses the search objective,
which adds the box penalty to the physical score. Lower is better.

Each `poses.pdbqt` MODEL carries `REMARK FERRUMDOCK` fields `PROFILE`,
`REPORTED_SCORE_KCAL_MOL`, `RANK`, `CANDIDATE_ID`, `CHAIN_ID`,
`PROPOSAL_INDEX`, `BOX_PENALTY` and `SEARCH_OBJECTIVE`.
`poses.sdf` uses the corresponding `FERRUMDOCK_`-prefixed tags and
`FERRUMDOCK_ATOM_SERIAL_MAP`. If search returns no feasible candidate, the
command publishes a header-only score table, empty pose files and a manifest
with the search `stop_reason`, then exits `1`. The S0 schema reports the
stop reason without the grid docking `status` field.
[Manifest and table writer](../crates/fd-cli/src/dock/ferrum_search.rs),
[Pose writer](../crates/fd-cli/src/writer.rs)

### Ferrum refinement artifacts

With `dock --refine-scoring ferrum-s0|ferrum-s1|ferrum-s2`, each pose in
`manifest.json` and `scores.tsv` records the `search_scoring_profile`
(`vina` or `vinardo`) and the canonical Ferrum `refine_profile_id`.
The manifest's run-level `objective` metadata describes the grid search and
also records the requested and evaluated refinement profiles, the exact-byte
SHA-256 of supplied features (`features_sha256`) and, for S2, supplied
parameters (`refine_parameters_sha256`).
Both digests contribute to the scientific configuration hash when supplied.
Pose energy fields use kcal/mol.

| Fields | Scorer and pose |
| --- | --- |
| `search_objective_search_stage`, `search_reported_score_search_stage`, `search_intermolecular_search_stage`, `search_intramolecular_search_stage` | Vina or Vinardo grid evaluation at the original search pose. The reported score uses the grid reporting correction. |
| `refine_objective_at_search_pose` | CPU direct Ferrum optimization objective evaluated at the original search pose. |
| `refined_reported_score`, `refined_intermolecular`, `refined_intramolecular` | CPU direct Ferrum evaluation of the written pose. The reported score is the sum of the two components. The generic `reported_score`, `intermolecular` and `intramolecular` fields carry these same values. |
| `refined_objective`, `box_penalty`, `intramolecular_reference`, `constraint_penalty` | The written pose's Ferrum objective is its physical score plus its box penalty. The Ferrum intramolecular reference and constraint penalty are zero. |
| `refined_objective_delta` | `refined_objective - refine_objective_at_search_pose`, using Ferrum at both poses. |

PDBQT writes separate search and refinement remarks, with
`SEARCH_OBJECTIVE_SEARCH_STAGE` on the `SEARCH_SCORING_PROFILE` line and
`REFINED_REPORTED_SCORE`, `INTER`, `INTRA`, `BOX_PENALTY` and
`REFINED_OBJECTIVE` on the `REFINE_PROFILE_ID` line. SDF uses the score table's
field names for the phase-specific energies, scorer IDs and
`refinement_rmsd_delta_angstrom`, uppercased and prefixed with `FERRUMDOCK_`.
Stdout and multi-seed aggregate files give the profile for their
best and pooled reported scores as `reported_score_profile_id`.
The `search_objective`, `SEARCH_OBJ` and `FERRUMDOCK_SEARCH_OBJECTIVE`
names belong to the existing path without `--refine-scoring`.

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

On Linux, preparation output files are opened with
`O_NOFOLLOW | O_NONBLOCK` and checked as regular files. The preparation runner
checks descriptor containment and bounded private file-backed I/O. External AI
scoring subprocesses are not supported. Executables run with the caller's
permissions. See the [preparation runner](../crates/fd-chem/src/prep_adapter.rs)
for the current timeout and output-limit behavior.

`prepare-input` checks destination directories by `(dev, ino)`.
It stages each file as a `create_new` (`0o600`) temp file next to its
destination, writes and syncs it, then publishes the PDBQT and then
`molecule.fdmol` with an atomic no-clobber `std::fs::hard_link`, so a partial
file is never visible at the destination. The staged descriptor stays open
until the guard drops. It takes each published file's `(dev, ino)` from the
staged inode and records it for rollback immediately. `publish()` reopens
with `O_NOFOLLOW | O_NONBLOCK` and checks `(dev, ino)` and `/proc/self/fd`
root containment (`descriptor_inside`) before verifying bounded descriptor
reads byte-for-byte against the in-memory adapter output already validated by
`prepare_molecule`. Then `confirm_published()` performs a separate
`O_NOFOLLOW | O_NONBLOCK` reopen after byte verification, checking `(dev, ino)`,
that the `/proc/self/fd` target equals exactly
`<canonical output dir>/<relative path>` (not merely a descendant of the
root), and that the parent directories are unchanged, before committing
rollback. Under `#![forbid(unsafe_code)]`, safe `std::fs` offers only
path-based `create_dir`/`create_new`/`hard_link`/`remove_file`, not raw
`openat`/`linkat`/`unlinkat` FFI. Per-file link visibility at the destination
is atomic and no-clobber (`hard_link`), but parent directories are not fsynced,
and a crash between publishing the PDBQT link and `molecule.fdmol` can leave an
orphaned PDBQT that makes retries reject `AlreadyExists` rather than overwrite.
Protection against a concurrent same-UID process
mutating `--out-dir` or staged temp paths is best-effort, and rollback leaves
a narrow `(dev, ino)` check-then-unlink race.
[Preparation CLI](../crates/fd-cli/src/prepare_input.rs),
[Preparation runner](../crates/fd-chem/src/prep_adapter.rs)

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

`journal.jsonl` contains a hash-chained header, task attempt intents,
observed evaluation counts, sealed terminal records with artifact SHA-256
digests, commits, and a final batch record. An interrupted task receives a
new attempt number and restarts from the request's declared seed and effort.
A prior attempt without observed work has unknown effort. An observation
after search preserves its count and marks refinement unknown until the
completed observation is durable. The journal captures task-level restart
and contains no saved Monte Carlo chain, optimizer or RNG state.

Each task writes to its own staging directory. The coordinator syncs and
seals the artifact set, atomically publishes the directory without
replacement, then appends and syncs the commit before acknowledging the
writer. An uncommitted published directory is verified and moved out of the
result path before a fresh attempt. The terminal batch manifest is
published after the batch summary and carries the journal prefix length
and digest. On exact recovery of an unfinished run, an unterminated tail is
archived under `.screen-journal` before appending to the verified prefix.
Complete corrupt records, mismatched artifact digests, and missing committed
artifacts cause execution failure. Terminal rows remain
in manifest order. After partial recovery, batch phase totals include all
terminal rows and wall time and throughput describe the current invocation.
The attempt journal accounts for known and unknown prior effort separately.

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
