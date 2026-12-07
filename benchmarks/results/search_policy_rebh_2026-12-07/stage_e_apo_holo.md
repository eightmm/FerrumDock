# Stage E: Apo / Holo Cross-Docking Benchmark (`3` strict-gate pairs, `14` excluded)

Admissible pairs (`3/17` probed): CA sequence-aligned (`CA RMSD <= 2.5 A`), crystal ligand aligned into apo frame, no unresolved altlocs/missing pocket heavy atoms (`14` candidates failed strict hygiene gates and are listed explicitly below).

## CPU 5-Arm × 30-Seed Paired Comparison (Apo vs Matched Holo)

| Pair | CA RMSD (A) | Arm | Apo Top-1 | Holo Top-1 | Δ (Apo − Holo) | Apo Top-9 | Holo Top-9 | Fails (Apo/Holo) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `apo_2ptn_3ptb` | 0.0961 | `mc-chains-v1` | 100.0% | 93.3% | +6.7 pp | 100.0% | 93.3% | 0/0 |
| `apo_2ptn_3ptb` | 0.0961 | `lga-v1` | 86.7% | 96.7% | -10.0 pp | 86.7% | 100.0% | 0/0 |
| `apo_2ptn_3ptb` | 0.0961 | `csa-v1` | 100.0% | 96.7% | +3.3 pp | 100.0% | 96.7% | 0/0 |
| `apo_2ptn_3ptb` | 0.0961 | `rebh_noswap` | 100.0% | 93.3% | +6.7 pp | 100.0% | 93.3% | 0/0 |
| `apo_2ptn_3ptb` | 0.0961 | `rebh_swap` | 96.7% | 96.7% | +0.0 pp | 96.7% | 96.7% | 0/0 |
| `apo_1ca2_1if7` | 0.2208 | `mc-chains-v1` | 0.0% | 10.0% | -10.0 pp | 23.3% | 23.3% | 0/0 |
| `apo_1ca2_1if7` | 0.2208 | `lga-v1` | 0.0% | 0.0% | +0.0 pp | 36.7% | 50.0% | 0/0 |
| `apo_1ca2_1if7` | 0.2208 | `csa-v1` | 0.0% | 3.3% | -3.3 pp | 20.0% | 56.7% | 0/0 |
| `apo_1ca2_1if7` | 0.2208 | `rebh_noswap` | 0.0% | 10.0% | -10.0 pp | 13.3% | 30.0% | 0/0 |
| `apo_1ca2_1if7` | 0.2208 | `rebh_swap` | 0.0% | 10.0% | -10.0 pp | 6.7% | 33.3% | 0/0 |
| `apo_1lvy_1elb` | 0.1983 | `mc-chains-v1` | 0.0% | 0.0% | +0.0 pp | 0.0% | 0.0% | 0/0 |
| `apo_1lvy_1elb` | 0.1983 | `lga-v1` | 0.0% | 0.0% | +0.0 pp | 0.0% | 0.0% | 0/0 |
| `apo_1lvy_1elb` | 0.1983 | `csa-v1` | 0.0% | 0.0% | +0.0 pp | 0.0% | 0.0% | 0/0 |
| `apo_1lvy_1elb` | 0.1983 | `rebh_noswap` | 0.0% | 0.0% | +0.0 pp | 0.0% | 0.0% | 0/0 |
| `apo_1lvy_1elb` | 0.1983 | `rebh_swap` | 0.0% | 0.0% | +0.0 pp | 0.0% | 0.0% | 0/0 |

## CUDA Resident-MC (`cuda_mc_matched_eval`, 30 seeds) Apo vs Holo

| Pair | Apo CUDA MC Top-1 | Holo CUDA MC Top-1 | Δ (Apo − Holo) |
| --- | ---: | ---: | ---: |
| `apo_2ptn_3ptb` | 90.0% | 86.7% | +3.3 pp |
| `apo_1ca2_1if7` | 0.0% | 6.7% | -6.7 pp |
| `apo_1lvy_1elb` | 0.0% | 0.0% | +0.0 pp |

## Explicit Apo Candidate Exclusions (`n=14`)

| Candidate | Apo PDB | Reason |
| --- | --- | --- |
| `apo_1s0q_3ptb` | `1S0Q` | apo contains 84 altloc records |
| `apo_1swa_1stp` | `1SWA` | CA alignment RMSD 17.86 > 2.5 A |
| `apo_3ry1_1stp` | `3RY1` | CA alignment RMSD 17.99 > 2.5 A |
| `apo_1hcl_1h1p` | `1HCL` | CA alignment RMSD 4.39 > 2.5 A |
| `apo_1pw2_1h1q` | `1PW2` | CA alignment RMSD 4.37 > 2.5 A |
| `apo_2hnp_1c83` | `2HNP` | resolution 2.85 > 2.50 A |
| `apo_1t48_1c86` | `1T48` | CA alignment RMSD 3.07 > 2.5 A |
| `apo_2cba_1g52` | `2CBA` | apo contains 40 altloc records |
| `apo_1l3f_1tlp` | `1L3F` | Meeko receptor preparation failed template matching for Lys E:219 and E:316. Diagnostics identified missing side-chain heavy atoms and bond mismatches |
| `apo_1hsi_1hsg` | `1HSI` | CA alignment RMSD 6.89 > 2.5 A |
| `apo_2hb4_1hpx` | `2HB4` | insufficient CA alignment pairs (97, chains=1/2) |
| `apo_1d1g_1drj` | `1D1G` | insufficient CA alignment pairs (0, chains=0/1) |
| `apo_1yes_1uy6` | `n/a` | holo 1uy6 not in panel_v2 |
| `apo_1l6j_1pph` | `1L6J` | insufficient CA alignment pairs (0, chains=0/1) |
