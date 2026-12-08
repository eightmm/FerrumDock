# Stage E: Multi-Pocket vs Single-Pocket Benchmark (`10` targets × `3` arms × `20` seeds = `600` runs)

Each multi-pocket target defines `primary` (crystal pocket) plus `decoy_a` and `decoy_b` (separated distant protein pockets discovered solely from receptor heavy atoms, min center distance >= 25 A).

| Mode | Direct Top-1 `<=2A` (95% CI) | Top-1 in Primary Pocket | Mean Evals | Mean Wall s/run | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `multipocket_3x6_18starts` | 16.00% ([5.00%, 28.00%]) | 97.50% | 29523 | 3.816 | 0 / 200 |
| `single_pocket_18starts` | 35.00% ([17.00%, 55.50%]) | 100.00% | 28782 | 2.283 | 0 / 200 |
| `single_pocket_6starts` | 18.50% ([5.50%, 34.00%]) | 100.00% | 9627 | 1.801 | 0 / 200 |

- `multipocket_3x6_vs_single_18` (`n=10`): `-19.00 pp` (95% CI `[-27.50, -11.50]`, W/T/L `0/1/9`, sign `p=0.003906`, Wilcoxon `p=0.003906`)
- `multipocket_3x6_vs_single_6` (`n=10`): `-2.50 pp` (95% CI `[-7.50, +2.00]`, W/T/L `2/4/4`, sign `p=0.6875`, Wilcoxon `p=0.3125`)

## Per-Target Multi-Pocket Breakdown

| Target | MP 3x6 Top-1 | MP Primary % | SP 18-start Top-1 | SP 6-start Top-1 |
| --- | ---: | ---: | ---: | ---: |
| `10gs` | 0.0% | 100.0% | 0.0% | 0.0% |
| `1hsg` | 0.0% | 100.0% | 15.0% | 0.0% |
| `1hpx` | 0.0% | 100.0% | 5.0% | 5.0% |
| `1jla` | 45.0% | 100.0% | 90.0% | 60.0% |
| `1stp` | 50.0% | 90.0% | 85.0% | 65.0% |
| `1c83` | 5.0% | 90.0% | 15.0% | 5.0% |
| `1etr` | 0.0% | 100.0% | 15.0% | 5.0% |
| `2p16` | 25.0% | 100.0% | 45.0% | 15.0% |
| `1az8` | 30.0% | 95.0% | 60.0% | 25.0% |
| `1v0p` | 5.0% | 100.0% | 20.0% | 5.0% |

The [paired allocation and ranking audit](pocket_allocation_replay.md) reconciles all 600 archived rows and compares candidate pools under identical pocket-start trajectories on two 1stp seeds.
