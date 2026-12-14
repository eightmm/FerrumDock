# Paired resident CUDA S0 pilot

The pilot uses 10GS and 1STP, seed 42, frozen prepared inputs and crystal-derived boxes from the [CUDA budget sweep](../cuda_budget_sweep_2026-12-09/RESULTS.md). Each target runs host MC and resident MC at 16 chains × 5 steps and 128 × 30. Both use CUDA direct FerrumScore S0, opt00, 128 local joint evaluations per solver call with separately counted replay, and up to nine poses. Both arms use the same sealed executable, including the optimized host path, and the same assigned GPU and pinned host CPU.

Historical note. The original study code, source digests, original checksums, reproduction commands and any study-specific launchers belong to the pinned pre-removal checkout. View the byte-exact original materials in the [original study directory](https://github.com/eightmm/FerrumDock/tree/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_s0_resident_2026-12-09). That commit pins these materials and does not identify the revision that built the measured binaries.

Submit one two-target array per GPU model using the site's GPU selectors. Pass the full NVIDIA model name, sealed release executable and binary checksum, prepared panel root, bundled PTX digest, private output root, and a checksum manifest for the launcher, worker and imported Python helpers.

```bash
pilot=benchmarks/results/ferrumscore_s0_resident_2026-12-09/pilot.sbatch
sbatch <site-GPU-options> "$pilot" "$expected_gpu_model" "$ferrumdock" \
  "$binary_seal" "$prepared_panel" "$ptx_sha256" "$private_output" "$source_seal"
```

Supported study devices are the NVIDIA GeForce RTX 5070 Ti and NVIDIA GeForce RTX 4070 Ti SUPER. Keep the output roots separate. Each command is capped at 150 seconds. The array is bounded at four docking commands per target and 15 minutes per target allocation. The first 16×5 command uses a fresh per-shard CUDA cache. The second reuses that cache, and both 128×30 commands run after the smaller pair. The order reverses between targets and again between budgets. Cache reuse does not remove process or CUDA context startup.

Per-target environment and per-budget comparison receipts are written alongside private native artifacts. Command latency spans launch through exit or timeout. Resident manifests provide upload, search-kernel, bank-kernel and download timing plus workspace bytes. The optional sampler polls assigned-device memory at one-second intervals, reporting valid samples and maximum observed MiB. These device-wide readings include other users of memory and may miss brief peaks. Zero samples leave the peak unavailable. The environment records the NVIDIA driver profiling restriction when readable. Achieved occupancy, hardware counters and host kernel-level timing remain unmeasured. Treat host and resident search clocks as implementation-specific stages, and use command wall time for the paired latency observation.

The scientific effort gate requires successful artifact validation, matching prepared identities, and exact consumed work across initialized chains, initialization attempts, attempted proposals, joint evaluations and replay evaluations. Full-ledger equality additionally checks proposal acceptances and local iterations as diagnostics. A terminal timeout, failure or mismatch in consumed work blocks a matched-effort performance claim for that pair. RMSD is direct receptor-frame heavy-atom RMSD against the frozen crystal. Compare S0 physical energy, confinement penalty and search objective separately. A rank-coordinate hash match is diagnostic. One seed per target gives descriptive observations and cannot establish statistical pose equivalence.

Keep coordinates, native manifests, device identifiers and raw logs in the private job output. Publish only sanitized scalar evidence. Run the conditional development panel once the pilot parity and timing gates pass.

## Conditional development panel

The development panel uses the same sealed resident executable and PTX across 24 target shards, with ten seed keys per shard. The launcher caps concurrency at two shards. Recalculate the source seal after the pilot helper's seed parameter change. Include the panel launcher and worker, the pilot worker, and its imported comparison and GPU-binding helpers. Use a fresh private output root. Submit only after the required CPU, GPU and pilot validation gates pass.

```bash
sbatch <site-RTX-5070-Ti-options> "$study/panel.sbatch" "$ferrumdock" "$binary_seal" \
  "$prepared_panel" "$ptx_sha256" "$private_panel_output" "$source_seal"
python3 -B "$study/panel_analyze.py" --raw "$private_panel_output" \
  --binary-sha256 "$binary_sha256" --ptx-sha256 "$ptx_sha256" --out-dir "$study"
```

Use `--partial` only for a stopped panel. Partial analysis records keys without receipts as unavailable and gives descriptive results on terminal intersections without a whole-panel interval. The cancelled #163 host arm remains a separate 74-key historical mask. Neither comparison reuses a host or Vina pose as a resident result, and the archived operating points differ in scorer or work accounting.
