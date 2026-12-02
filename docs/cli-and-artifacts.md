# CLI, result artifacts, and run accounting

Updated 2026-12-02. FerrumDock provides experimental empirical docking and
screening on prepared inputs. Run `ferrumdock --help` for command syntax and
`ferrumdock status` for the capabilities of the current build.

## 1. Current command surface

| Command | Current behavior | Output |
| --- | --- | --- |
| `status` | Reports implemented capabilities and CUDA build status without probing hardware. | Text report on stdout. |
| `atom-types` | Lists raw AutoDock labels and explicit Vina XS parameters separately. | Type tables on stdout. |
| `inspect-pdbqt PATH` | Validates atom records and serial uniqueness. Rejects `MODEL` containers and skips topology records. | Atom counts and charge summary on stdout. |
| `inspect-prepared PATH` | Imports an `fdmol-v1` manifest and its PDBQT, validating the declared graph, torsion tree and provenance. | Molecule and atom-map diagnostics with assigned XS types on stdout. |
| `inspect-input PATH` | Inspects PDB, PDBQT, SDF (V2000/V3000), mmCIF (`_atom_site`) or single-frame XYZ. Applies the selected inspection policy where applicable. | Text or `--json` diagnostics on stdout. |
| `prepare-input` | Runs an explicitly selected external adapter and validates its prepared output for the requested receptor or ligand role. | `molecule.fdmol` (`fdmol-v1`) and its referenced PDBQT in `--out-dir`. Text or `--json` provenance and cache key on stdout. |
| `score-complex` | Scores the input pose of a prepared complex on the CPU with analytic Vina or Vinardo terms in direct (default) or grid mode. | Score components and scoring metadata on stdout. |
| `plan` | Validates a design-only docking configuration as a dry run. | Plan on stdout. |
| `score-pair` | Evaluates one CPU reference pair using manual radii/features, explicit XS types, or explicit AD4 types with `--ad4`. | Pair energy and derivatives on stdout. |
| `demo` | Runs CPU BFGS on a synthetic quadratic. | Solution, evaluation counts and termination on stdout. |
| `dock` | Runs single-complex Monte Carlo search with local optimization on prepared inputs using the CPU or CUDA backend. | `poses.pdbqt`, `poses.sdf`, `scores.tsv` and `manifest.json` (`fd-dock-run-v1`) in `--out-dir` on completion. |
| `screen` | Streams a JSON task manifest (`fd-screen-manifest-v1`) through single-device docking with receptor-grid caching. | Docking artifacts under `--out-dir/tasks/<task_id>/` as available, plus `batch_summary.tsv` and `batch_manifest.json` (`fd-screen-batch-v1`) in `--out-dir`. |
| `rescore` | Sends retained poses from a completed docking run to an external `fd-rescore-batch-v1` adapter. | `--out-json` (`fd-rescore-result-v1`) and a ranking on stdout. The result records the external score direction and unit alongside the separate empirical score. |

### Inputs, execution and exit codes

- `inspect-input` reports unresolved preparation-policy choices with exit 2.
  XYZ reports `inspected-only` and skips preparation policy enforcement.
  Inspection writes no prepared files. Chemical preparation remains the
  responsibility of the external adapter used by `prepare-input`.
- `dock` takes prepared receptor and ligand `.fdmol` paths and an explicit box
  supplied with `--box-json` or with `--center` and `--size`.
  `dock` and `screen` support Vina and Vinardo with optimizers `opt00` through
  `opt03`. After either search backend, `dock --refine-direct rescore` evaluates
  retained poses with the CPU direct objective and `minimize` also attempts
  bounded CPU local optimization. The default `none` uses grid scoring for the
  final results. The optional stage records grid and direct scores separately.
  [Direct refinement](open-decisions.md#q-007-resolution)
- `screen --manifest` accepts a JSON object with a `tasks` array and optional
  `schema_version` set to `fd-screen-manifest-v1`, or a bare task array. Relative
  task paths resolve from the manifest's directory. Task-level seeds and work
  limits override the corresponding batch CLI defaults. Each task gets a row
  in the batch summary when the batch is written.
- `rescore` reads `manifest.json`, `scores.tsv` and `poses.pdbqt` from the
  completed run. The adapter protocol is for final scoring without gradients.
  External rank follows the adapter's declared score direction and retains each
  pose's original dock rank. `prepare-input` and `rescore` protect existing
  outputs from overwrite.

Exit 0 indicates success. Exit 1 covers execution failures, including a demo
that fails to converge and a docking search with `no_valid_pose`. Exit 2 covers
usage and validation errors. `screen` exits 0 only if every task completes and
exits 1 after writing both batch files if any task fails. A batch-level failure
such as CUDA initialization can exit 1 before batch files are written. Invalid
batch arguments or manifest content exit 2 before tasks run.

### Support boundaries

CUDA execution requires a supported build, driver and device. A failed CUDA
request terminates without CPU fallback. `screen --device-ordinals` is CUDA-only
and mutually exclusive with `--device-ordinal`. A list must contain unique,
non-negative integers. A single ordinal selects that device. An invalid list
exits 2. A valid list of two or more ordinals exits 1 before reading the
manifest or writing artifacts.
CLI fan-out and validation on two or more physical GPUs remain open.

Docking uses analytic pair terms. Upstream Vina spline tables and full
Vina/GNINA parity remain open. AD4 is limited to the CPU pair reference.
External preparation and rescoring use caller-supplied adapters. The `rescore`
command takes a model name. Model selection, trained weights, project license
selection and release packaging remain open. [Verified environments and release gaps](release-checklist.md)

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

### Docking and screening output layout

A completed `dock` run writes its pose files and score table before publishing
`manifest.json` with status `completed`. When the search produces no feasible
pose, it writes a header-only `scores.tsv` and a `no_valid_pose` manifest, then
exits 1. `screen` uses the same run layout for completed tasks and records all
terminal task outcomes in the batch summary and manifest.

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

The initial release can stop without resume. Checkpoint/resume is deferred
unless profiling demonstrates that restart cost justifies it. A later checkpoint
must version RNG state, chain state, optimizer state, input/scorer hashes and
candidate identity; restoring coordinates alone is not an equivalent resume.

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
