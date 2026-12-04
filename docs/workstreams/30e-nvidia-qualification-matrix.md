# WS30-E [P0 release gate] — NVIDIA cross-generation conformance

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-06.
Baseline 95e197fa. Documentation-only, no GPU access or job submission.
Integrate #21 parity, #31 release, #51 cross-operation conformance,
#52 operational qualification and #53 runtime implementation; no
duplicate benchmark system. AMD/Apple/Intel and other GPU vendors
and non-Linux packages are out of current scope.

## E01: Explicit supported capability rows
Candidate test matrix, not support claim: Turing 7.5, Ampere 8.0/8.6,
Ada 8.9, Hopper 9.0, Blackwell relevant 10.x/12.x. Prioritize available
NVIDIA hardware (RTX 8000, RTX A5000/A6000, RTX PRO 6000 class) as
resources permit. One successful card does not qualify every model,
architecture revision or driver. Record actual GPU/CC, OS/CPU, driver
API and installed version when known, visible ordinal and allocation,
binary/PTX/ABI/source hashes, requested operation/profile/precision/
budget and resolved mapping. Separate build-only, discovery, module
load, smoke, full scientific conformance and performance qualification.
For each row use tested/failed/unsupported/not_run/blocked status with
evidence; generic compatible but unqualified not advertised. Older CC
support only if separately justified and qualified, not new port now.

## E02: Same artifact and scientific comparisons
Use WS30-D exact released-candidate archive on clean driver-only
machines; test CPU no-driver and explicit CUDA unavailable before
dispatch. Live test generic PTX and any qualified optional variant
from B, per-device selected mapping and actual kernel digest. Validate
score/gradient and grid/direct references, optimizer and search
ledger, selected pose geometry/validity, rank and scientific work
under declared tolerances. Test currently supported operations and
scorers only, extend rows as native CUDA score/minimize, AD4,
FerrumScore, ensemble and Parquet land; no unqualified claims.
Compare solo/packed/full/tail and fixed seeds, mixed ligand ragged
where supported, CPU independent reference; no assumption of bitwise
agreement across architectures/FP32 vs FP64. Retain full failure
denominator and actual spent/unknown effort.

## E03: Operational tests and evidence
Cold/warm JIT, startup and module lifetime, actual memory and shared
resource limits, low VRAM controlled capacity failure, driver/version/
unsupported target errors, visible-device selection, safe cancellation,
slow output and recovery (#52). Actual 1/2/4 GPUs only when authorized
and available; mixed capability GPUs if available, per-device context
and routing. Do not reset shared GPUs, bypass allocation or submit
jobs automatically. Mocked capability/fault tests in CPU CI do not
count as live GPU rows. Measure E2E throughput/quality at identical
scientific effort, startup cost, peak RSS/VRAM, GPU idle and packaging
overhead; specialized kernels promoted only for reviewed measured
benefit and parity. Record explicit blockers for unavailable cards.
No performance target fabricated before benchmark plan review.

## E04: Release gate
Consume WS30-A–D tests, #51/#52 result evidence, #59/#67 native
data/chemistry readiness. Keep one maintained support matrix in
existing release checklist/manifest, source-linked actual revision
and evidence; update README/PROJECT/status/doctor consistently.
Require clean binary, legal/dependency checks, exact integrity,
scientific conformance and actual supported driver/device rows before
advertising support; fail qualification if required live tests absent.
A narrow supported release can exclude untested rows after explicit
review; do not require all NVIDIA generations to be available before
any internal artifact, and do not promise universal support. No
AMD/Apple backend backlog. Actual license/public release separate
owner decision. No hardware tests, support announcement or release
performed by this PR.
