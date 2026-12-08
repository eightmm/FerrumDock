# Paired primary-weighted pocket allocation replay

On 1STP, equal allocation recovered 10/20 rank-one poses within 2 Å and
primary-weighted allocation recovered 12/20 (+10 percentage points). Across seeds, 10
hit under both policies, 0 under equal only, 2 under primary-weighted only, and 8 had
no hit under either policy.

## Protocol

One prepared 1STP receptor–ligand pair and three explicit boxes from the [frozen panel
v2 inputs][freeze] were used in both policies. The primary box was derived from the
crystal pocket. The 20 master seeds are the complete prior multipocket roster, 42–61,
including seeds 42 and 45 from the [earlier trajectory audit][prior].

| Arm | Policy | Starts in primary / decoy A / decoy B |
| --- | --- | ---: |
| Equal | `equal` | 6 / 6 / 6 |
| Primary-weighted | `primary-weighted:primary` | 11 / 4 / 3 |

Both policies used FerrumDock's CPU FP64 Vina grid profile with MC and opt00,
one bound logical CPU, 18 total
starts, 15 MC proposals per start, a 128-evaluation local cap, at most five
initialization attempts and 54 requested modes. The reservation per run was 270 MC
proposals, 46,080 search evaluations and 18 direct ranking evaluations. The first
policy run alternated by seed parity. Each invocation had a 30-second timeout. The
published rank-one pose is selected by the CLI's pooled direct intermolecular plus
intramolecular energy. The hit metric is direct receptor-frame heavy-atom RMSD ≤2 Å
using the frozen crystal serial map and exported PDBQT coordinates.

## Selection and realized work

| Arm | Run outcomes | Rank-one pocket counts | Terminal outcomes |
| --- | --- | --- | --- |
| equal | `success` 20 | `decoy_a` 2, `primary` 18 | `candidate` 354, `pdbqt_infeasible` 6 |
| primary-weighted | `success` 20 | `primary` 20 | `candidate` 353, `pdbqt_infeasible` 7 |

The analyzer matched 260 shared RNG seeds, 260 identical full terminal receipts, and
233 shared heavy-atom coordinate sets at PDBQT precision. Every pair shared 13
pocket/ordinal positions. Terminal receipts track actual work under the same caps. All
terminal work was reported exact in 40/40 runs.

| Arm | Observed terminals | Init joint evaluations | Proposal joint evaluations | Direct rank evaluations | Unresolved evaluations | Median CLI wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equal | 360 | 26,807 | 586,723 | 354 | 0 | 2.439 |
| primary-weighted | 360 | 24,510 | 574,995 | 353 | 0 | 2.355 |

Both arms completed 360 initialization solves and 5,400 proposal solves. The ledger
recorded zero energy-only or other objective evaluations. The wall times
include CLI startup, input loading, grid construction, search, ranking and output.
They are descriptive observations from one job.

| Master seed | Equal rank one, pocket/ordinal | Direct RMSD (Å) | Weighted rank one, pocket/ordinal | Direct RMSD (Å) |
| ---: | --- | ---: | --- | ---: |
| 42 | `primary/2` | 0.925 | `primary/2` | 0.925 |
| 43 | `primary/4` | 0.579 | `primary/4` | 0.579 |
| 44 | `primary/0` | 0.983 | `primary/0` | 0.983 |
| 45 | `decoy_a/4` | 42.934 | `primary/8` | 0.798 |
| 46 | `primary/5` | 0.476 | `primary/6` | 0.634 |
| 47 | `primary/2` | 8.131 | `primary/7` | 8.064 |
| 48 | `primary/3` | 7.904 | `primary/6` | 7.949 |
| 49 | `primary/2` | 0.634 | `primary/8` | 0.990 |
| 50 | `primary/2` | 0.914 | `primary/2` | 0.914 |
| 51 | `primary/3` | 0.315 | `primary/3` | 0.315 |
| 52 | `decoy_a/2` | 42.834 | `primary/9` | 7.734 |
| 53 | `primary/3` | 8.019 | `primary/9` | 7.991 |
| 54 | `primary/3` | 2.545 | `primary/6` | 8.085 |
| 55 | `primary/4` | 7.940 | `primary/4` | 7.940 |
| 56 | `primary/5` | 8.008 | `primary/5` | 8.008 |
| 57 | `primary/5` | 0.802 | `primary/5` | 0.802 |
| 58 | `primary/4` | 8.257 | `primary/9` | 0.881 |
| 59 | `primary/4` | 0.930 | `primary/4` | 0.930 |
| 60 | `primary/4` | 2.709 | `primary/4` | 2.709 |
| 61 | `primary/4` | 0.989 | `primary/4` | 0.989 |

The two recovered hits came from added primary starts. Seed 45 changed from
`decoy_a/4` at 42.934 Å to `primary/8` at 0.798 Å. Seed 58 already ranked a
primary-pocket pose first under equal allocation and improved from 8.257 Å to 0.881 Å
under weighted allocation. At seed 52 a switch from a decoy winner to a primary winner
still missed 2 Å.

The per-run denominator includes every planned seed. This is an exploratory comparison
on one development target with privileged knowledge of the crystal pocket. Its outcome
cannot establish the allocation effect across the earlier multi-target panel or
performance on apo or predicted receptor ensembles. Equal remains the default.

## Reproduction and provenance

- Slurm job `2841` completed with exit `0:0` on one bound logical CPU
  (Intel Core Ultra 7 265KF). Its 19:37 allocation included the release
  build, 40 docking invocations and the workspace checks. Strict Clippy and
  the FD-009 example passed. The workspace suite recorded 1,001 passed,
  zero failed and 100 ignored.
- Base `a1e56b793a5d3891b536aca5ded0e7be87e569a3` and runtime patch SHA-256 `f94951a9a8dead91cf183e8df9551e661e7c55f10262f23ba7a1ea3d5ca4c449`. Source seal SHA-256 `3d61e3299fe8f66f9cfcf9d11567fa48d2ff49069b4de415d60547db02f622ae`.
- Locked offline release binary SHA-256 `b7e573e1be69042acf376c6777c1a81b8ec3b63c07620b2bc23b3eeeebcd576d` built with rustc 1.85.1 (4eb161250 2025-03-15).
- The following SHA-256 values identify the frozen inputs.
  - `receptor.fdmol` — `4b4d176057b3e25d61c3fb2000d62f8b4285060a83990b4ef34a8c2139385851`
  - `ligand.fdmol` — `7e4409d6abff967ab8e48c272247bd68bd9c0e4ccf471864a7b92dcd0b3aefe7`
  - `receptor.pdbqt` — `9245f3fcb45cb29a8b7c53ab5fcc50fdd7ea99bb9f66a0fbcae3d70617575a10`
  - `ligand.pdbqt` — `4cabeede73bb53b0b1547791ab520a6ecefe0a8db658c5d3b72b8b2fdd5d07a1`
  - `1stp_sites.txt` — `082761ea7f81c1c0a78adedf6315f5747eec2225f11ebc1e309b5ce32178c177`
  - `crystal_ligand_heavy.json` — `607fcb2b9cf36dcbb0235da19347c948e2ced72042d5ddfc76210b558006099c`
- Private scalar audit SHA-256 `ba04397d556e99a5d7cdcfeb826f8f895656fe9b105be40d6b22c179d7940619` and attempt timing/status TSV SHA-256 `c3d3c55d462db7aad2cb37e72992ebd384656d51c79bc48dabf630850177a45a`.
- [Slurm runner](replay.sbatch) records the exact CLI request. Recheck private receipts below after setting `OUT` to the completed job directory and `P2_DIR` to the verified panel v2 directory.

```sh
python3 benchmarks/pocket_start_allocation_panel.py "$OUT" \
  "$P2_DIR/targets/1stp/crystal_ligand_heavy.json"
```

[freeze]: ../search_policy_rebh_2026-12-07/panel_v2_provenance_and_jobs.md
[prior]: ../search_policy_rebh_2026-12-07/pocket_allocation_replay.md
