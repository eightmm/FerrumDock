# Cooperative RE parameter screen (CPU, 2026-12-19)

Exploratory, working tree based on `ea330151`, pinned Rust 1.100.1. Both
experiments use the same frozen executable SHA-256
`f0f84c2d11f6168e54e745b4c7941810d1bb87a4f253cd55f56e79e78f5aad28`.
The CLI default, Vina scoring parameters, hard promotions and CUDA are unchanged.

## Protocol

Use the [original comparison](RESULTS.md) and
[one-change arm definitions](../../../docs/search-and-pose-spec.md#single-parameter-re-comparisons).
All 82 development targets, seeds 42–46, 16 common starting poses, opt00,
Vina, 128 local evaluations, cap 32,768 jointly counted evaluations per run,
including both cross calls per attempted swap. Each arm uses the same
15% hard promotion reserve and retains the checkpoint restart. Measure
`common_output.top1_valid_success_2a` and `topk_valid_success_2a` (K=9):
retained-graph receptor-frame RMSD ≤2 Å and limited internal geometry checks
on the same pose. Also report direct Top-1 RMSD ≤2 Å. No PB-valid check,
no reference-based reranking, no equilibrium sampling or speedup claim.
The search times exclude setup and output and used ten concurrent processes.

Frozen rule: rank the seven new arms by development Top-1 hits, then Top-9,
then command order. Take one to PB2 against fixed RE/8 without retuning.
These data have been used in earlier experiments; not a blind test. Paired
95% bootstrap intervals use the same target resampling procedure as in the
original pilot. Unadjusted intervals do not remove winner-selection bias.

## Development results

| Arm | Top-1 /410 | Top-9 /410 | Direct /410 | Swaps accepted/attempted | Median search ms |
|---|---:|---:|---:|---:|---:|
| S1 | 159 | 218 | 140 | — | 387.94 |
| v1 | 157 | 214 | 137 | — | 392.69 |
| RE/8 | 163 | 224 | 143 | 2937/4294 | 401.63 |
| RE/2 | 168 | 225 | 152 | 14259/21694 | 413.70 |
| RE/4 | 169 | 227 | 150 | 6829/10102 | 409.95 |
| Weak | 148 | 205 | 130 | 3517/4404 | 405.58 |
| Strong | 175 | 250 | 167 | 2065/4119 | 399.57 |
| Nonlinear | 166 | 225 | 153 | 2451/4282 | 389.82 |
| Cold | 171 | 223 | 146 | 2486/4265 | 400.97 |
| Hot | 173 | 231 | 153 | 3226/4287 | 403.47 |

All 4,100 runs had status `ok`. The three control arms reproduced all 1,230
prior quality and work receipts. `1lpz` seed 42 initialized 15 slots for all
arms (31,039 calls). At `1tow` seed 42 only the nonlinear ladder initialized
15 slots (31,046 calls, 17,419 before the checkpoint). The original validator
assumed identical prefix spending across all soft ladders. It now checks
unused prefix and suffix quotas for partial starts on changed ladders separately;
full initializations and the historical same-ladder checks retain exact equality.
No rows were dropped. The remaining runs spent the cap. Only the nonlinear
arm had different total spending: 13,431,429 instead of 13,433,151 calls.

Selected `coop_re8_strong` (λ 1/.7/.4/.2, temperature energy 1.2). Against
RE/8, Top-1 gained 55, lost 43: +2.93 pp [−1.95, +7.81]. Top-9 gained 67,
lost 41: +6.34 pp [+1.46, +11.46]. Top-1 in the ≥13-torsion subset was
4/80 vs 5/80, so the aggregate increase does not establish a flexible-ligand
advantage. Higher exchange acceptance alone was not a good selection criterion.

## PB2 pocket follow-up

All 2,780 CPU receipts validated on 139 prepared complexes × five seeds ×
four arms. The 2,085 control rows reproduced earlier work and quality results.
`7PK0_BYC` seed 44 spent 31,031 calls in each arm. `7ELT_TYM` seed 42 spent
31,033 calls only in Strong (partial initialization); the other arms spent
32,768. Both cases missed Top-1 and Top-9 in all arms. All other rows spent
the cap. No failures were excluded from the paired comparison.

| Arm | Top-1 /695 | Top-9 /695 | Direct /695 | Median search ms |
|---|---:|---:|---:|---:|
| S1 | 293 | 395 | 270 | 355.58 |
| v1 | 290 | 396 | 268 | 362.76 |
| RE/8 | 297 | 405 | 278 | 360.10 |
| Strong | 287 | 413 | 262 | 354.26 |

Strong gained 62 and lost 72 Top-1 hits vs RE/8 (−1.44 pp, 95% CI
[−4.32, +1.44]); Top-9 gained 81 and lost 73 (+1.15 pp [−1.87, +4.17]).
Counting the 169 preparation failures as misses gives 287 vs 297 and 413 vs
405 out of 1,540. On ≥13 torsions, Strong achieved 26/125 vs 29/125 Top-1.
The development Top-1 improvement did not replicate. Retain fixed RE/8 as
research comparator; no default change. These are limited geometry checks,
not full PoseBusters joint success.

## Replay

Use one command per `$id` from the development split, with `$fixtures` set
to `data/local/panel_v2/targets` and new output paths. For PB2, use the
`meeko_pocket_v1` prepared rows and `targets_pocket_v1` directory, with only
`factorial_s1,steric-cooperative-v1,coop_re8,coop_re8_strong`.

```sh
cargo build --release --locked --offline -p fd-cli --example search_policy_bench
arms=factorial_s1,steric-cooperative-v1,coop_re8,coop_re2,coop_re4,coop_re8_weak,coop_re8_strong,coop_re8_nonlinear,coop_re8_cold,coop_re8_hot
target/release/examples/search_policy_bench --fixtures "$fixtures" --complexes "$id" \
  --seeds 42,43,44,45,46 --budgets 32768 --local-evals 128 --repeats 1 \
  --grid-threads 1 --arms "$arms" --output "$id.jsonl"
python3 benchmarks/search_policy_comparison.py "$id.jsonl" --summary-json "$id.summary.json"
```
