# Where did close cooperative candidates go?

On 16 December 2026, steric cooperative v1 generated a qualifying hard
candidate within 2 Å in **443 of 820** CPU development attempts. At most
50 published poses preserved a hit in **415**. The top pose hit in **284**.

The primary outcome was loss of every hit between hard archive eligibility
and the published list. This occurred in **28/820 attempts** on 20 of the
82 targets (3.41%, target bootstrap 95% interval 2.07–5.00%). A target
resample keeps all ten seeds together. We used 10,000 draws in sorted
target order with seed 20261216. All 820 attempts completed. Failures and
timeouts stay in the denominator.

| First point at which a hit is missing | Attempts |
|---|---:|
| No eligible hard hit observed | 377 |
| Hit eligible but absent from the published list | 28 |
| Hit published at ranks 2 through 50 | 131 |
| Hit at rank 1 | 284 |

In the 28 losses, every hit was suppressed by an earlier representative
in 24 attempts. In the other four, some hits were suppressed and the rest
were past the 50th representative. No attempt lost all its hits solely
because of the 50-mode limit. The selector compares a candidate to retained
representatives using a strict distance below 2 Å. A close neighbor of a
representative can be within 2 Å of the reference even when the
representative is outside that radius.

| Candidate partition | Rows | Rows within 2 Å | Attempts with a hit |
|---|---:|---:|---:|
| Eligible before selection | 105,294 | 5,848 | 443 |
| Published | 35,961 | 471 | 415 |
| Suppressed by a representative | 60,209 | 5,330 | 402 |
| Unvisited tail after filling the list | 9,124 | 47 | 28 |

The last three rows partition candidates. Their sets of attempts overlap.
Hits use direct ordered heavy-atom RMSD in receptor coordinates without
alignment or symmetry correction. The reference enters only after the
ordered selection has replayed against the actual output IDs.

| Depth | 1 | 3 | 9 | 10 | 20 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| Attempts with a hit | 284 | 356 | 394 | 397 | 408 | 415 |

At depth 20 a perfect selector of already published poses could rescue at
most 124 additional attempts. At depth 50 this upper bound is 131. These
are ceilings computed with the reference. A ranking policy must be tested
without it. The data cannot locate losses before hard eligibility, separate
the causal effect of restart donors, or establish physical validity.

## Reproduction and checks

Use the [pinned development manifest](../../panel_v2/manifest.json) and
prepared inputs only. The release CPU executable was built from the
checkout at `86c2b7b5bc02315e316f61977da8b50ec29ce084` with Rust 1.100.1
and LLVM 23.1.5 on Linux x86-64. The embedded source revision was null.
The collected build receipt and executable pin identify the binary.

- Source SHA-256 `65fc86676c304dd85aea8243f4b5ca3e27080101d42b2e968b94e4e33c74c469`
- Executable SHA-256 `1d9af5a30718bd5e535fc63728f50f5e7a8e8d36a150578473545e8636f1f4a5`
- Panel SHA-256 `1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb`
- Selection reader SHA-256 `350e8546d73fc33d836682c42475aaa1447bebe947ef390f6e466a0f6b8ff310`

Vina, opt00, 16 walkers, seeds 42 through 51, 0.375 Å spacing, one CPU
thread, cap 32,768, local cap 128 and up to 50 modes. The timeout was
150 seconds per process. All attempts reached the cap for a total of
26,869,760 joint evaluations. The coordinate trace adds I/O, so these
runs do not measure speed.

From this directory, verify the published counts without a dataset.

```sh
python3 -B replay.py check
```

For a fresh collection set `FD` to a compatible executable, `TARGETS` to
the prepared targets directory and `PRIVATE` to a new private output
directory. Keep the per-candidate coordinate and lineage traces private.

```sh
python3 -B replay.py run "$FD" "$TARGETS" "$PRIVATE"
```

[attempts.tsv](attempts.tsv) has one row per target and seed. A first-hit
rank of zero means no hit. `bank_sha256` pins the ligand, ordered serials,
candidate coordinates, energy and lineage in candidate ID order before
labeling. The checker validates the public table and computes the summary.
Regenerating the bank hashes requires the private inputs. The eligible
counts and effort matched the [lineage run](../steric_lineage_cpu_2026-12-16/RESULTS.md)
per attempt. The published counts and first-hit ranks matched the
[depth run](../steric_depth_cpu_2026-12-16/RESULTS.md). No first-hit rank
changed when measured again from the rounded PDBQT output. The development
results leave independent MC as the default.
