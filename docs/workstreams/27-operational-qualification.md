# WS27 — Four-GPU screening deployment, recovery and sustained qualification

Baseline [ac297f3](https://github.com/eightmm/FerrumDock/commit/ac297f3414d81a2e72edb2080890001c1b212edf), 2026-12-05. The stdlib [qualification tool](../../benchmarks/ops_qualification.py) checks collected screen results, sustained telemetry and exported restart snapshots. Its [tests](../../benchmarks/tests/test_ops_qualification.py) exercise synthetic rejection cases on CPU. A local CPU screen smoke checked native artifact compatibility. Live CUDA smoke, sustained monitoring, fault injection and multi-GPU performance evidence remain open.

Scope covers qualification and reproducibility for authorized single-node NVIDIA 1/2/4-GPU workloads. #25 owns driver/scheduling/memory, #30 owns durable task journal/cache/recovery, #31 owns broader scientific and packaging evidence, and #49 owns ragged/ensemble device execution.

## Evidence and limits

Existing screen supports thread-owned per-device sessions (`--devices`), compatible batches, a prepared-input prefetch/output worker and a grid cache. The historical O18 tests passed on one Blackwell device and skipped the two-device case. That result applies to the recorded revision. On a one-GPU allocation, the qualifier records 2-GPU and 4-GPU rows as `blocked_insufficient_devices`. This work did not run a CUDA workload. The [release checklist](../release-checklist.md#4-cpu-vs-gpu-validation) records separate runtime checks.

| Work item | Implemented in the qualifier | Evidence still needed |
| --- | --- | --- |
| O27-01 | Native artifact and request checks, kernel provenance and one-GPU smoke gate | Assigned single-GPU smoke with captured device telemetry |
| O27-02 | Fixed-work scaling comparisons, wave memory growth, queue wait, credits, leases and tail checks | Persistent live sustained run and physical 2/4-GPU trials |
| O27-03 | Exported snapshot, artifact and evaluation-ledger integrity checks | Runtime snapshot export and controlled live interruption and recovery |
| O27-04 | Markdown and JSON summaries with blocked rows and task failure counts | Qualification report from an authorized live allocation |

## O27-01 — Reproducible launch and preflight

Build a small documented shell/Python orchestration harness only outside the Rust compute core, reusing existing Slurm and comparator helpers where applicable. No AI scoring, no CUDA C++ backend, no runtime Python requirement for prepared-only docking. Use the root host pin Rust 1.100.1, locked offline release build, bundled Rust PTX identity and explicit binary path. Validate checksums, CLI capabilities, prepared input identities, output filesystem space, CPU affinity/thread budget and actual visible devices before work.
This protocol uses no separate compatibility compiler. Results recorded with
the earlier 1.85.1 pin keep their original scope and do not qualify a 1.100.1
binary.

- Supply an example Slurm script with configurable account/partition/time/cpus/memory/gres, requiring user-specified settings; do not assume cluster account names, privileged access, or submit jobs automatically. One node, one allocation, one process with visible local ordinals 0..N-1 for built-in multi-device screen. Respect CUDA_VISIBLE_DEVICES; record physical GPU UUID mapping, no hardcoded physical ordinal. Separate multi-process/shard comparator is explicit; no accidental oversubscription. Node-spanning distributed execution is not required.
- Operator run directory includes binary/source/PTX digests, driver, exact argv/env allowlist, resource allocation, input manifest hashes, output schema, timestamps and per-device telemetry. No secrets or raw environment dump. Immutable input list and stable task IDs. Existing output no-clobber/overwrite policies respected.
- Document independent CPU preparation, prepared-only run, smoke validation, restart from verified journal, artifact verification, failure troubleshooting and supported matrix. No implicit download/install or external model.

The bounded Linux CPU rehearsal is available without changing the existing GPU
scaling path:

```sh
python3 -B benchmarks/screen_scaling.py --cpu-smoke --binary "$fd" --out "$RUN_ROOT/cpu-smoke"
python3 -B benchmarks/ops_qualification.py --mode smoke --input "$RUN_ROOT/cpu-smoke/ops-evidence.json"
python3 -B benchmarks/ops_qualification.py --mode smoke --input "$RUN_ROOT/cpu-smoke/ops-evidence.json" --require-live-gpu
```

The runner requires an explicit executable, exercises four mixed pinned
prepared complexes on CPU, audits ordered terminal rows, drained pipeline,
released credits and native artifact hashes, and records measured whole-process
wall time, wait4 process peak RSS, native per-task `total_ms`, and exact task
identities. A second isolated launch intentionally uses a missing receptor;
its classified failure, one-task denominator, wall time, drain and credit state
are recorded separately in `report.json`. The successful four-task row is what
the existing smoke auditor can accept; the intentional failure remains visible
as its own rehearsal record rather than turning the successful evidence into a
failed gate. `--require-live-gpu` must still reject this CPU-only evidence.
Native task time is the runtime's prepare + receptor-grid build + search +
direct-refinement + artifact-write sum; it excludes process startup and
inter-task pipeline overhead. The process wall time includes startup, screening,
and shutdown. The separate rehearsal denominator reports all five planned task
attempts, including the intentional failure.
Neither path probes CUDA in the CPU runner. The dedicated Linux/glibc test uses
`LD_DEBUG=libs` for help, version, status and real CPU score-complex, minimize,
dock and screen commands. It first confirms the trace detects an attempted
`libcuda.so.1` lookup; environments without glibc loader tracing report that
capability as absent. This is a no-device-compute test, not GPU qualification.

## O27-02 — Physical 1/2/4-GPU qualification workload

Use existing prepared complexes and deterministic replicated mixed topology/receptor/ligand tasks (distinct ligand graphs and conformers as available; label replicated/synthetic workload clearly). Include small/large/variable torsion ligands, multiple receptor grids, multi-seed and supported double ensemble separately. Do not acquire new datasets or fit parameters (#40 stays deferred); scientific confirmation beyond smoke is #31.

- Verify singleton/packed vs same logical 1-device workload; run strong scaling (identical tasks at 1/2/4 GPUs) and weak scaling (constant tasks per GPU), cold/warm grids and slow preparation/output conditions. Fixed scientific budget, profile, seeds, precision, selection and validity across arms. Run actual distinct-ligand path when #49 supports it; otherwise mark that row blocked.
- Measure synchronized full wall including I/O/preparation as applicable, tasks/s, p50/p95 actual task completion (not prorated kernel share), per-device load imbalance, GPU memory allocated/high-water/free, host RSS/pinned staging, queue depths, cache churn, H2D/D2H and device compute. Record startup/warmup separately; at least three repeated trials if authorized, report variability and background load. Scaling efficiency and throughput use completed tasks, all planned tasks and failures remain visible.
- Include sustained bounded run (proposed configurable 15–30 min or N repeated waves on assigned resources) and small-tail/empty-queue behavior. Track memory/credit high-water over time and detect monotonic leaks, resource starvation and duplicate/missing IDs. No unapproved large compute reservation or automatic retry loops.
- Compare static sharding against dynamic grid-aware routing only after #25 implements it, keeping science invariant. Operational batch-size shrink cannot lower requested evaluations or precision. Device-local caches and context ownership remain isolated.

## O27-03 — Restart/fault operational acceptance

Reuse #30 journal and #25 worker failure contract. Separate prepared input failure, OOM before work, partial/unknown device work, failed publication, interruption and fully verified success. Restart must validate exact input/config/binary/kernel/attempt identity and completed artifacts, refuse inconsistent or corrupted records, and preserve spent/unknown work; do not silently rerun scientific budget or overwrite validated success. Checkpoint resume only for a capability with tested RNG/chain/bank/archive state; otherwise explicit fresh attempt with provenance.

- Test controlled process interruption and restart in isolated disposable output directories, invalid artifact hash, truncated journal tail, slow/full output, device unavailable and mocked worker fatal error. Live fault tests must not reset shared GPUs or disrupt other jobs; use safe fault injection. A terminated worker cannot claim completion or migrate live raw context handles; unstarted tasks may be reassigned if supported. Document retry limits, terminal states and nonzero exit semantics.
- After recovery, independent validator counts exactly one final terminal record per logical task and full attempt lineage; complete successful artifacts match uninterrupted fixed-work results where promised, failures remain visible. Detect leaked allocations/leases and partial publications. Record known vs unknown effort distinctly.

## O27-04 — Release/operator handoff

Produce a compact qualification report with actual hardware/driver/visibility, source and loaded PTX hashes, command, workload and scientific identity, 1/2/4 scaling tables, sustained memory chart, restart/failure results, unsupported cases and blockers. CPU CI checks script argument validation and artifact/report schema without pretending it is live GPU evidence. Live hardware lane is explicit, user-authorized and must not pass if required devices unavailable. Preserve ordinary CPU-only workflow.

#31 covers supported release scope and packaging. FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. [D-015](../open-decisions.md#d-015--q-019-resolution)

WS26 consumes hardware evidence for capability gates. WS27 owns deployment/qualification glue and runbook, not scientific policy or compute implementation. No default change before measured evidence.

## Acceptance

- Reproducible smoke launch and report on a real assigned single GPU; actual 2/4-device validation for advertised multi-GPU claims (if not available, mark blocked).
- Compare identical task/seed identities, scientific accounting and independent validity across devices; no silent fallback, missing rows or unbounded memory. Report real throughput and efficiency with uncertainty; no speedup target claimed without measurements.
- Tested fault/recovery workflow with bounded logs/resources and validated outputs. The validator checks exported snapshot integrity today. Live interruption and recovery testing remain a separate acceptance step.

## Operator runbook

Build on the pinned Rust 1.100.1 host toolchain. Use a fresh run directory on
a filesystem with adequate free space and retain the binary digest and version
output.
Select an explicit CPU thread budget within the process affinity. Prepare
inputs separately with the [optional bridge](../raw-preparation-bridge.md) or
use the [pinned prepared fixtures](../../fixtures/pdb_complexes/manifest.json).
Keep input manifests and their referenced files unchanged during collection.

```sh
cargo +1.100.1 build --release --locked --offline -p fd-cli
fd="$(pwd)/target/release/ferrumdock"
"$fd" status
"$fd" screen --help
sha256sum "$fd" kernels/rust-ptx/fd_cuda_kernels.ptx
df -h "$RUN_ROOT"
nvidia-smi --query-gpu=uuid,pci.bus_id,name,driver_version,memory.free --format=csv
```

Set `RUN_ROOT` to an existing working directory, `SCREEN_TASKS` to a prepared
screen manifest and `CPU_THREADS` to the assigned thread count. Run CPU smoke
with `--backend cpu` and omit the device option. For assigned CUDA hardware:

```sh
"$fd" screen --manifest "$SCREEN_TASKS" --out-dir "$RUN_ROOT/smoke" \
  --backend cuda --devices 0 --cpu-threads "$CPU_THREADS" --scoring vina \
  --exhaustiveness 2 --mc-steps 4 --local-evals 64 --num-modes 3
```

For Slurm, an operator can wrap the launch using the allocation's local
ordinals. Set all resource variables for the authorized site before executing.
This example uses a single process on one node. Derive the ordinal-to-UUID
mapping from CUDA-visible devices in the job environment. The `nvidia-smi`
inventory may include devices outside that mapping.

```sh
# W is 1, 2 or 4 within the assigned physical GPU count.
srun --account="$ACCOUNT" --partition="$PARTITION" --time="$TIME_LIMIT" \
  --nodes=1 --ntasks=1 --cpus-per-task="$CPU_THREADS" --mem="$HOST_MEM" \
  --gres="gpu:$W" python3 benchmarks/screen_scaling.py \
  --binary "$fd" --gpus "$W" --out "$RUN_ROOT/scaling-$W"
```

The [scaling runner](../../benchmarks/screen_scaling.py) provides fixed-work
trials, native paths and whole-run times. Its `fd-screen-scaling-v1` JSON
uses a different schema and lacks some WS27 telemetry. Normalize native
artifacts and collector samples to the format below. For sustained
qualification, instrument one persistent run and record telemetry by
drained wave, including a small final wave or empty drain. Independent process
restarts between waves would hide process-lifetime leaks.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 benchmarks/ops_qualification.py --self-test
python3 benchmarks/ops_qualification.py --mode smoke --input evidence.json --require-live-gpu
python3 benchmarks/ops_qualification.py --mode scaling --input evidence.json --require-multi-gpu
python3 benchmarks/ops_qualification.py --mode sustained --input evidence.json
python3 benchmarks/ops_qualification.py --mode fault-check --input recovery.json
python3 benchmarks/ops_qualification.py --mode report --input evidence.json \
  --out-json qualification.json --out-md qualification.md
```

Exit 0 indicates that the requested evidence gate passed. Exit 1 indicates
invalid evidence or an unmet gate. Valid reports that fail a gate still emit
the tables and reasons, including insufficient devices and terminal failures.
Invalid evidence is rejected before publishing a summary. Exit 2 denotes
command-line usage errors. JSON is written to stdout by default. File
outputs require fresh paths and existing parent directories.

## Qualification evidence format

The input JSON object has `schema: "fd-ops-qualification-v1"`, `host`,
`provenance`, and `rows`. An optional `recovery` array has the same case
objects as fault-check mode. Use UTF-8. Duplicate keys and non-finite
numbers are rejected.

| Section | Required fields |
| --- | --- |
| `host` | `cuda_visible_devices` (raw string or null), `driver_version` (NVIDIA driver string), `cuda_version` (CUDA Driver API integer such as `13000`), and `devices` (CUDA-local `ordinal`, physical GPU `uuid`, `pci_bus`, and `name` for each device). Version values may be null without CUDA. Physical duplicates, including partitions with a shared PCI address, are rejected. |
| `provenance` | `source_revision` (full Git hash), `binary_sha256`, `kernel_source_sha256`, and `bundled_ptx_sha256`. Use the matching checkout to validate kernel source and bundled PTX against the [kernel manifest](../../kernels/rust-ptx/manifest.json). |
| Each row | Unique `id`, `kind` (`smoke`, `strong`, `weak`, `sustained`), `gpu_count` (0 for CPU, or 1/2/4), and `status` (`measured`, `blocked_insufficient_devices`, `blocked`, `skipped`, `mock`, or `dry_run`). Unmeasured rows supply a `reason`. Match smoke mode to `smoke`, scaling mode to `strong` and `weak`, and sustained mode to `sustained`. |
| Measured row | Exact `argv`; `screen` with `out_dir` relative to the input JSON and `batch_manifest_sha256`; `loaded_ptx_sha256` (null for CPU); `request` and `request_sha256`; `metrics`; and `gpu_metrics` (empty for CPU). |
| `request` | Scoring `profile`, search `precision` (`fp64` for CPU or `fp32` for CUDA), `effort` (`exhaustiveness`, `mc_steps`, `local_evals` as explicit integers), `selection` (`num_modes`, `rmsd_metric`, `rmsd_cutoff_angstrom`, `refine_direct`), and `tasks` (each `task_id`, `seed`, and `input_sha256`). |
| `metrics` | Integer `planned`, `completed`, `failed`, `cancelled`, `host_rss_bytes` (peak RSS), `wall_seconds` (synchronized full run), `tasks_per_s`, `task_latency_ms` (task ID to actual elapsed milliseconds for every terminal outcome), `p50_task_ms`, and `p95_task_ms`. |
| Each `gpu_metrics` entry | CUDA-local `ordinal`, `high_water_bytes`, `min_free_bytes`, `h2d_ms`, `d2h_ms` and `compute_ms`. Stage totals can overlap. Collect device samples on the selected physical boards and identify the sampling boundary in the run notes. |
| Scaling row | `comparison` (a cohort label shared by arms that differ in width, such as `static-warm`). Strong arms retain identical task/seed/input identities. Weak arms extend the same workload at constant tasks per GPU. Compare only cohorts with a 1-GPU baseline. |
| Sustained row | `limits` with `host_rss_growth_bytes`, `vram_growth_bytes` and `max_ready_wait_ms`; `waves` must include at least three non-empty workload waves in order. An optional final empty drain does not count. Each sample must report positive high-water bytes per selected GPU and a maximum ready wait no longer than the run wall time (0.001 ms rounding allowance). |
| Each wave | One-based `wave`, `planned_task_ids`, `terminal_task_ids`, `tail_flushed`, `pending_tasks`, `outstanding_credits`, `outstanding_leases`, `max_ready_wait_ms`, `host_rss_bytes`, and `gpu_high_water_bytes` (ordinal strings mapped to per-wave peaks, empty on CPU). |

Use the SHA-256 of Python's
`json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)`
encoded as ASCII for `request_sha256` and task `input_sha256`. The task input
object has `molecules` containing `receptor` and `ligand` objects, each with
`fdmol_sha256` and `pdbqt_sha256`, plus `box` containing
`center_angstrom`, `size_angstrom` and `penalty_stiffness` as emitted by the
native task manifest. Freeze the intended request before launch and compare
it with the saved task manifests. Hash binary, batch manifest, source and
PTX files over their file bytes.

Throughput uses completed tasks divided by full wall time. Use nearest-rank
latency percentiles over all planned terminal samples (including failed and
cancelled tasks). Preserve the scheduler's failure kind and account for each
task once. The validator cross-checks successful task provenance and artifact
digests with the native batch and docking manifests and requires useful work
from every selected GPU for a passing measured row. It checks supplied
telemetry and does not sample the machine. A schema-valid export provides
auditable evidence when its producer and preserved original files are trusted.

For sustained rows the validator also checks available native scheduler
receipts in the hashed batch manifest. Drain maxima must be complete and zero.
If any scheduler field is present, require the complete native receipt.
This includes `ready_wait_attempts`, `max_ready_wait_ms` and `ready_wait_reason`
even if all `scheduler_*` fields are absent. Each
owner/window has a constant task count and live samples cross successive
terminal intervals (bursts can skip intervals). An exit drains its segment;
the next segment starts a new ledger and clock. Cross-check the newest 512
samples against untrimmed live and drain counts, dispatch attempts, device
ordinals, host and output credits, slot leases and maximum waits. Compare
exit totals exactly when all exits survive, otherwise bound the retained
counts. Exclude reused tasks and pre-dispatch multi-device outages from the
scheduler total, not from the request or failure denominator. For each GPU,
count completions beyond its retained exit total. The sum of these deficits
must fit within the reused tasks plus scheduled tasks missing from retained
exits. A surplus on one device cannot cover another device's completions.
Exits must release work, slots, leases and credits; cached grid bytes may remain.
Missing optional profiling history is not evidence of a clean native drain.

2027-01-01 validator check: four malformed ownership cases passed before
this check and failed afterwards. An independent enumeration of 16,530
synthetic two- and four-device completion distributions agreed with the
validator (0–2 retained tasks per device and 0–2 reused tasks, all completed).
All 60 archived single-device 1k receipts from `ordered-panel1` passed.
Neither check is a live multi-GPU qualification.

The sustained gate compares first-to-peak and net RSS and VRAM growth across waves
against their configured growth limits (failing closed even when transient dips
occur between waves). Record all waves at the same boundary
and include the observed peak ready-queue wait per wave. The validator
requires each wave to drain and checks that the disjoint planned IDs cover
the full request, with exactly one matching terminal ID per task.

### Optional stage profile

`screen --profile-stages` adds `stage_profile_ms` to `batch_manifest.json`.
When it is present, the summary carries a `stage_profile` object on the
measured row and the Markdown report adds a "Stage profiles" section. Batches
without it remain valid evidence. The profile is descriptive and never affects
the gate.

| Field | Meaning | Present |
| --- | --- | --- |
| `total_ms` | Elapsed time from the start of the native screen command until its tasks finish, before final batch and dataset publication | Every profile |
| `stage_profile_ms` | Summed intervals by native stage name, for measured stages only | Every profile, possibly empty |
| `stage_timing_ms` | Summed task phases, failed grid builds and CUDA kernel/transfer times (`*_ms_total`) | Every profile |
| `managed_host_charge_peak_bytes` | Peak scheduler host charge | CPU and one-device runs only |
| `verified_tasks_reused` | Committed tasks restored from the journal, an integer from 0 to `tasks_total` | Journaled runs only |
| `mixed_timing_scope` | Scope of each timing and charge field, added by the qualifier | When at least one task was reused |

`total_ms` is captured before the command publishes `batch_summary.tsv`,
`batch_manifest.json` and any Parquet dataset, so it excludes that work.
`metrics.wall_seconds` covers the whole invocation, from process launch to exit,
including startup and final publication. Use `wall_seconds` for throughput and
do not treat the two values as the same interval.

Stage and phase sums can overlap across workers, tasks and nested intervals.
They can exceed `total_ms` or wall time and must not be added together or read
as a critical path. Managed host charge is scheduler accounting. Use
`metrics.host_rss_bytes` for measured process RSS.

After a resume with reused tasks, `stage_timing_ms` sums the records of reused
and current tasks, except `grid_build_failed_ms_total`. That field, `total_ms`,
`stage_profile_ms` and the managed host charge cover the current invocation
only. Do not derive stage shares or overhead across the two scopes.

JSON keeps the manifest's millisecond values. Markdown prints the stage table
at the same precision and rounds the run overview to four significant digits.

To read the breakdown of one native batch collected with `--profile-stages`,
pass its manifest to the existing module from the repository root:

```sh
PYTHONPATH=benchmarks python3 -B -c '
import json, sys
from pathlib import Path
import ops_qualification as ops
batch = ops.read_json(Path(sys.argv[1]))
print(json.dumps(ops.stage_profile(batch, batch["configuration"]["devices"]), indent=2))
' "$RUN_ROOT/smoke/batch_manifest.json"
```

This prints `null` for a batch without `--profile-stages`. It checks the profile
fields only. For audited evidence, use `--mode report` and read
`rows[].stage_profile` from the JSON summary.

## Restart and fault evidence format

`--mode fault-check` reads an object with `schema: "fd-ops-recovery-v1"` and a
nonempty `cases` array. Each case has a unique `id` and `interrupted_dir`
and `recovered_dir` paths relative to the input JSON. Use separate quiescent
directories. Each contains:

- `manifest.json` with `schema: "fd-ops-snapshot-v1"`, an `identity` object
  with `config_sha256`, `input_sha256`, `binary_sha256` and `kernel_sha256`,
  a `planned_evaluations` map from task IDs to original budgets, and the
  raw-file `journal_sha256`.
- `journal.jsonl` with one UTF-8, newline-terminated object per closed attempt.
  Include `task_id`, one-based `attempt`, `status`, Boolean `terminal`,
  `effort`, and `artifacts` (relative path to SHA-256). Status is
  `completed`, `failed`, `cancelled`, or `interrupted`. The last can only
  be nonterminal. Include a `reason` and an empty `artifacts` map for
  non-success records. A completed task requires published artifacts with
  matching bytes and fully known effort.
- Files referenced by successful attempts. Keep published artifacts at their
  original relative paths in both snapshots.

Each effort object has integer `planned`, `worked`, `unstarted`, and
`unknown`. The last counts budget whose execution state is unknown.
`worked + unstarted + unknown` must equal the reservation. For subsequent
attempts, the reservation must equal the preceding known unstarted work.
Unknown budget remains quarantined and visible in the result. If all remaining
work is unknown, a zero-budget terminal failure can close the task. The
recovered journal must start with the interrupted journal byte for byte, then
close all remaining logical tasks exactly once. Test bad hashes and partial
JSONL records in disposable copies and keep the original files immutable.

This snapshot schema is an operator export contract. The native ensemble
work ledger records dispatches and outcomes and [has no automatic resume
path](../cli-and-artifacts.md). Export only data supported by the actual
ledger and measured artifacts. Capture a genuine dispatch with unknown
outcome as a closed interrupted attempt with explicit unknown effort. A
truncated raw journal must be preserved as failed integrity evidence.
The validator checks exported snapshots offline. Live recovery, full output
filesystem behavior and approved worker fault injection still require
runtime-level evidence.
