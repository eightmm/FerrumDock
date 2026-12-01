# CLI, result artifacts, and run accounting

Status: current behavior inventory plus proposed contracts for FD-008 and later.
Updated 2026-12-01. Commands labeled **proposed** are not implemented by this
documentation change. The current executable remains the reference bootstrap.

## 1. Current command surface

| Command | What it actually does | Molecular output |
| --- | --- | --- |
| `status` | Reports implementation capabilities; does not probe a CUDA device | None |
| `atom-types` | Lists raw AD labels and explicit XS parameters separately | None |
| `inspect-pdbqt PATH` | Checks atom records and duplicate serials; rejects MODEL containers | None; topology records are not validated |
| `plan` | Validates a small design-only configuration and prints it | None |
| `score-pair` | Computes one explicit/manual pair contribution and derivatives | None |
| `demo` | Runs CPU BFGS on a synthetic quadratic | None |
| `dock` | Returns an explicit not-implemented error | None |

Current exit codes are 0 for a successful implemented command, 1 for an
execution failure or nonconverged demo, and 2 for an invalid/unsupported request.
The inspector is not a substitute for a future whole-molecule validator.

## 2. Proposed command responsibilities

The first molecular commands should consume the explicit prepared representations
in [prepared-input-spec.md](prepared-input-spec.md). Do not add a convenience
flag that silently prepares a raw PDB/SDF with undocumented chemistry defaults.
Preparation adapters, if added, must name their toolkit, version, options and
output mapping. This project does not initially replace a chemistry toolkit.

| Proposed operation | Inputs | Outputs and acceptance boundary |
| --- | --- | --- |
| `validate` | A prepared molecule and its declared source/mapping data | Complete diagnostics; no inferred repair unless a named preparation operation was explicitly selected |
| `score` | One prepared receptor, ligand pose, scorer profile and box if relevant | Named score components and the exact reporting/reference convention |
| `minimize` | Prepared complex and starting poses; optimizer and evaluation budget | Accepted final poses, objective values, termination and evaluation counts |
| `dock` | Validated prepared complex, box, search/optimizer settings and seed | Ranked diverse poses, per-task result and run manifest |
| `benchmark` | A versioned workload manifest and explicit comparator configuration | Raw per-case records and aggregate report; no automatic dataset download |

These names specify responsibilities; their flag syntax and serialization are
to be finalized during FD-008. An example using a future prepared JSON file is
not evidence that the current CLI can load it. `score-pair` keeps its narrower
meaning even after `score` exists.

### Configuration rules

Use a documented precedence: explicit CLI options override explicitly loaded
configuration, which overrides versioned defaults. Record the effective values
and their origins. Unknown keys, contradictory modes, repeated flags, incompatible
scorer/optimizer combinations, and ambiguous units are errors. A configuration
file path must be explicitly selected; do not silently search unrelated folders.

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

The following is the minimum semantic contract, not a frozen JSON schema.
Use a versioned serialization when FD-008 implements it. [benchmarks.md](benchmarks.md)
defines the scientific timing and reporting requirements.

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
with each score. An AI pose probability or predicted affinity will be a separate
named field if a later adapter is implemented.

### Proposed output layout

The initial molecular release should produce one run directory with a manifest,
one task-results table and pose files linked by stable task IDs. A practical
proposal is `manifest.json`, `tasks.jsonl`, and `poses/<task-id>.sdf`; a PDBQT
writer is a separate documented output capability. This layout is not emitted
by the current CLI.

SDF output must use an authoritative chemical graph and reversible atom map.
Coordinates and AD labels alone do not recover bond order or missing hydrogens.
If that graph is unavailable, fail the requested SDF output rather than inventing
bond orders. Preserve original stereochemistry and explain whether hydrogens are
retained, transformed or reconstructed under a recorded preparation rule.

Requested pose count is a maximum, not permission to duplicate candidates to
fill a file. Fewer distinct valid poses must be reported honestly. An empty set
is an explicit `no_valid_pose` outcome, not a successful empty scientific result.

## 5. Failure, cancellation, and output integrity

Validate configuration and shared receptor inputs before starting GPU work.
Per-ligand failures can be isolated only under an explicitly selected batch
continuation policy. The initial strict mode stops on invalid input. Batch
continuation is a later FD-010 capability with per-task errors and accounting.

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

Keep the current 0/1/2 CLI behavior until versioned molecular semantics are
implemented. A proposed distinct partial-result exit code belongs in FD-008/
FD-010 design and tests before use; this document does not allocate it silently.

## 6. Completion tests for this contract

FD-008 must verify effective configuration precedence, malformed/unknown keys,
explicit backend failures, stable atom mapping in output, correct score metadata,
zero-valid-pose behavior, overwrite protection, interruption during output and
manifest/artifact consistency. FD-010 adds mixed success/failure batches and
per-task restart/identity checks if retries are supported.

A fresh checkout should reproduce the documented small prepared-input example
on a declared supported environment. Examples must say whether they are synthetic
numerical fixtures, prepared molecular fixtures or empirical benchmark data.

## Streaming batch execution companion

[Streaming CPU–GPU pipeline](streaming-pipeline-spec.md) refines FD-010/011 scheduling and ownership, with proposed operational CLI controls distinct from scientific configuration. Finite input identity preflight does not require preparing the full dataset before launch. Result publication and ledger accounting remain required even when batches complete out of order.
