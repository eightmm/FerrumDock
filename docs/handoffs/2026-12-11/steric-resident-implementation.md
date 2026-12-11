# Steric cooperative resident implementation — next executable increment
Baseline b64559e; #194 CPU reference branch 338fcb7 passed CPU CI, not merged.
Parent workstream #190, not a competing search algorithm. Rebase/review #194
first, retain historical T08 and baseline MC replay, do not merge draft
without owner/reviewer authorization. No large benchmark in this sprint.

## C0: CPU contract and CLI
- Review/rebase #194 (fd-optim/src/mc_search/steric_bank.rs). Preserve existing
  T08 names and counted budget/failure behavior. Test the checkpoint promotion
  path with rejected local solves, reserve exhaustion, cancellation, bank
  underfill and hard-energy-only final ranking.
- Add one opt-in policy id steric-cooperative-v1 to existing dock/research
  capability and scientific config, not a separate CLI or scheduler. CPU
  reference must use the actual Vina grid/reference evaluators from
  fd-scoring/molecular_steric.rs and validated repulsion-grid evaluator.
  Initial 16 slots (4 per lambda), single seed/rigid prepared Vina, opt00;
  fail closed on unsupported scoring, device, restraints, ensemble or
  population flags. Expose explicit total counted evaluation cap with positive
  bounded parsing (no time-cap claim). Record policy id, seed, objective IDs,
  reserve, epoch work and promotion/checkpoint diagnostics. Default MC unchanged.
- Test real prepared fixture, deterministic replay, score re-evaluation, exact
  total charged work, failure rows. CLI must not return a soft-only pose.

## C1: GPU fixed-lambda objective
- Reuse hard Vina grid and add immutable weighted intermolecular repulsion
  lattice with identical grid origin/spacing/type interpolation and boundary
  semantics. E_lambda = E_hard + (lambda-1)*E_rep. Derivative of the actual
  interpolated objective; intra, box and other penalties unchanged. Lambda 1
  calls the existing hard path without correction, no accidental new math.
- Reuse fd-cuda/grid.rs, resident_mc.rs, mc.rs, cross_ligand/resident.rs,
  device/fd-cuda-kernels/src/lib.rs. Add checked ABI offsets, grid identities,
  byte sizes and per-slot lambda/precision. No duplicated full receptor grid
  per lambda, no host callbacks per local solve. Build Rust-authored PTX with
  tools/build-kernels/build_rust_ptx.sh; include source + PTX + manifest together.
- CPU FP64 vs device value and gradient at shared coords across four lambdas;
  compare finite differences away from interpolation faces. Lambda=1 hard
  regression; atom bounds and invalid lambda/NaN tests. Run real GPU tests
  and report resource sizes, device, driver, PTX hash and numerical tolerances.

## C2: Resident epoch and hard bank
- Extend the existing chunk/checkpoint state, do not restart RNG on an epoch
  boundary. Four fixed cohorts (1.0, .8, .6, .4), equal slots in first
  implementation; keep 16-slot CPU parity fixture and expose a bounded
  256-chain CUDA recipe only after correctness. Two exploration epochs with
  per-chain quotas, midpoint promotion at two-thirds exploration (not wall
  time), 15% total hard reserve split up to half at checkpoint, remaining at
  terminal. Count all initialization, proposals, solves and promotion; do
  not consume unused work by creating new hidden evaluations.
- At checkpoint download bounded candidate descriptors/coordinates only;
  local archives compare energies within their own lambda and stable RMSD
  metric. Hard-minimize selected soft candidates via existing opt00, validate
  geometry/box/finite score, then offer to one common CSA-style hard bank
  (capacity 16, 2 Å initial recipe; same criterion as #194). Two hard slots
  restart from hard-qualified bank, two fresh in reference configuration;
  scale only by explicit versioned CUDA recipe and preserve quotas. No swap,
  adaptive allocation, additional bank hierarchy or new optimizer.
- Upload only updated recipient state. Device owner/thread/stream lifetimes
  and event barriers remain explicit. Failed/OOM/cancelled task retains exact
  terminal accounting, no fallback or budget reduction. Output hard archive
  independent of sampling bank; stable rank/tie keys, common hard reference.
- Add single-device CLI smoke, fixed starts/RNG receipts, hard-replay and
  no-soft-output tests, cancellation and bounded workspace. Then extend the
  same supported policy to screen (mixed-width qualification, no new
  scheduler). If any test is blocked, record rather than invent success.

## C3: Benchmark handoff only (do not execute large cohort)
Integrate this explicit arm into PoseBusters runner after both same-backend
policies expose counted caps; use #209's validity/receipt fixes. Freeze two
arms, actual work and exact seed keys, per-target paired bootstrap; no tuning
on the 308. Add tiny synthetic or anchor-level validation only. Do not add
other search algorithms or datasets; no default promotion until evidence.

Expected code PR sequence: C0 after #194, C1 numerical kernel, C2 resident
controller, then C3 runner plumbing. Each includes tests and provenance.
