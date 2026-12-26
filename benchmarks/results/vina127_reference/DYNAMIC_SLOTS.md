# Bounded dynamic launch slots

Pilot on a shared RTX PRO 6000 Blackwell Max-Q (driver 580.178.04), Linux x86_64, working tree based on `ea330151`, release executable SHA-256 `41cf941a6f7c0d0dfe3a3d4186503d9234d30fa4c440033878a3390874b06a40`. No change to the bundled PTX. GPU lock serializes local trials but not external use.

`screen --dynamic-slots` stages up to two windows of 16 stream workspaces under the device byte limit and `--max-inflight`. It submits at most 16 chunks concurrently. A bounded nonblocking event scan selects a ready snapshot, falling back to the oldest when none is ready. A finished slot starts the next staged group instead of waiting for the last group of the first window. No pinned host data are read until the usual event and stream synchronization. This is host-side scheduling of GPU launches, not in-kernel work stealing, mid-wave input intake, or GPU candidate clustering. Cached workspace reuse was off for these comparisons.

Single process per cell, fixed 3PTB receptor, seed 42, Vina opt00 resident MC 1024×15, local cap 128, output worker, 9 modes, no direct refinement. Same order as [10k pilot](RESIDENT_10K.md) first 128 and [mixed 248](HETERO_SCREEN.md). All 1,504 tasks completed and released credits. Process wall includes output. Differences count tasks relative to FIFO16 for each input set.

| input | mode/window | wall s | ligands/s | refills | out of order | eval count differences | pose hash differences |
|---|---|---:|---:|---:|---:|---:|---:|
|128|FIFO16|9.886|12.95|0|0|0|0|
|128|dynamic16|9.951|12.86|0|77|0|0|
|128|dynamic32|9.676|13.23|55|74|0|0|
|128|FIFO32|10.110|12.66|0|0|1|0|
|248|FIFO16|34.886|7.11|0|0|0|0|
|248|dynamic16|34.810|7.12|0|108|4|2|
|248|dynamic32|35.260|7.03|107|163|6|2|
|248|FIFO32|37.134|6.68|0|0|13|7|

No change to the best reported scores in either panel. Dynamic32 reduced time relative to FIFO32, but not consistently relative to FIFO16. One pass per cell is not a basis for changing defaults. The evaluation and pose differences also occur without dynamic scheduling. Concurrent floating-point atomics into shared atom-gradient destinations are one possible source; the table alone does not identify the cause.

## Matched 1,000-task comparison

The same first 1,000 inputs as the [10k pilot](RESIDENT_10K.md), seed 42, 16 processes per arm (15 × 64 + 40), same order and box. The frozen executable predates the resume-key change; these were fresh runs. `screen_batch_compare.py` timed subprocess wall once per batch. All 3,000 tasks completed. Single pass, no enrichment or pose-quality comparison.

| arm | seconds | ligands/s | completed proposals | evaluations |
|---|---:|---:|---:|---:|
| FIFO16 | 82.810 | 12.08 | 15,187,605 | 2,039,474,626 |
| dynamic32 | 82.398 | 12.14 | 15,187,605 | 2,039,474,845 |
| Uni-Dock 1.2.0 balance GPU batch | 78.315 | 12.77 | unreported | unreported |

Dynamic32 took 0.50% less time than FIFO16 (10/16 batches faster), but 5.21% longer than Uni-Dock (5/16 faster). No default change. Native per-task proposal counts and printed best scores matched throughout. Evaluation counts differed for `wehi_02761` (+41), `wehi_00113` (+114), and `wehi_09193` (+64); only `wehi_00113` had a different pose file.
