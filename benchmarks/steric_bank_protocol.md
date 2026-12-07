# Hard and steric-softened search with a hard-reference restart bank

**Draft experiment after the hard-MC bank comparison.** R2 already supplies four conditions per ladder at fixed 1.2 kcal/mol, with steric scaling applied only to the weighted intermolecular repulsion. Its no-swap variant runs today. The four-cell comparison below requires a common controller, a hard-only condition schedule and checkpoint instrumentation. [R2 implementation](../crates/fd-optim/src/mc_search/replica/steric.rs) · [Existing v3 protocol](search_policy_protocol.md#matched-steric-replica-exchange-comparison)

| Exploration objective across slots | Independent fresh restart | Hard-reference bank restart |
| --- | --- | --- |
| All hard, λ = [1, 1, 1, 1] | H0 | H1 |
| R2, λ = [1, 0.8, 0.6, 0.4] | S0 | S1 |

Use four ladders of four slots, fixed slot order, zero swaps and identical raw starts. Keep the R2 slot roles even in the all-hard row. Only position zero of each ladder emits immediately eligible hard minima. Other positions follow the same pending-queue geometry checks, two-candidate cap per slot per eight-round epoch and terminal hard-promotion path in all cells. Supplying hard evaluators to every slot while claiming the fixed R2 λ labels would corrupt the run receipt; record the actual four λ values and the role of each slot.

## Checkpoint and work

1. Reserve `floor(0.15 * total cap)` for final hard promotion in every cell. Apply the checkpoint at two thirds of the remaining exploration allowance, with the same deterministic slot quota partition and truncation in every cell. Charge initial solves and fresh-restart initialization to exploration. At a cap of 393,216 calls this leaves 58,982 for promotion and 334,234 for exploration; record actual expenditure, any unresolved reservations and unused calls by stage.
2. Freeze four corresponding hard recipient slots, one per ladder, before seeing energies. In H0/S0 restart these four from fresh starts. In H1/S1 give two the same fresh starts and initialize the other two from distinct feasible hard-bank members. Preserve the other 12 slots, including RNG and remaining quota. Predeclare the recipient assignment and fresh-start RNG. If fewer than two bank parents qualify, use that recipient's preassigned fresh start and record the reason. Keep recipients and sort order identical across rows.
3. Observe four designated hard slots for the parent bank in **all four** cells. An eligible donor has an actual hard local result, finite objective, valid geometry and matching ligand, receptor, box, grid and score profile. Keep the same capacity, RMSD convention and cutoff as the hard-MC ablation. A reused hard local result carries its provenance and actual prior cost. If the destination needs any additional evaluation, debit it. Soft candidates wait for terminal promotion and cannot influence this checkpoint. Existing R2 promotes at the end; admitting soft-derived parents earlier would introduce a separate intervention.
4. At finalization, promote the pending candidates under the hard objective using R2's bounded deterministic policy. Preserve parent, source slot, source λ, soft/hard candidate IDs, input pose hash, hard evaluation count, objective and rejection/geometry reason. Use only qualified hard poses for selection and any downstream reranking. Keep a separate output-only archive; a candidate can contribute to its slot's queue even if a native move was rejected. Emit no-swap counters and check zero exchange attempts, successes and cross-Hamiltonian calls.

The control cells each inject four independent new starts; two of these are the matched fresh controls in the bank cells. The primary estimand is the change from fresh to bank restart within each row. Existing standalone independent MC and unmodified R2/no-swap are useful contextual baselines; they have different restart and retention rules.

## Analysis and acceptance

Pair target, seed, cohort hash, scorer, output metric, cap and local solver. Freeze the same development split as the preceding experiment and report all four results on every planned task. On each target, average paired seed outcomes, then compute `H1 − H0`, `S1 − S0`, `S0 − H0`, `S1 − H1`, and the interaction `(S1 − S0) − (H1 − H0)`. Bootstrap targets carrying all four cells and their seeds together. Report percentage-point effects and confidence intervals with absolute valid Top-1/Top-9 success at receptor-frame 2 Å. Include failure, unsupported, bank-underfill and unpromoted counts; an unresolved receipt blocks an equal-work claim. Also report what fraction of successful Top-9 sets require a soft-derived hard promotion. Keep an explicit mapping from every ranked pose to its hard qualification.

Run fixed joint cap and matched search-wall experiments separately, including terminal promotion in each deadline. Record elapsed setup, search, promotion, selection and end-to-end wall times. Profile grid memory and hard-promotion occupancy before considering a resident implementation. Check that all-hard/all-hard replay with the same seed gives identical bank decisions; fabricate a low-scoring soft candidate with failed hard geometry in a unit test and ensure it reaches neither a parent slot nor the ranked output. Test empty banks, exhausted promotion budget, cancelled solves and indeterminate work. Apply the preregistered search quality and throughput gates from the preceding experiment. A favorable interaction alone does not justify adoption if S1 loses to the simpler hard controller at matched work or wall time.

## Runnable baseline

From the repository root with provisioned dependencies, exercise the existing v3 control and validator in a new output directory:

```sh
out=$(mktemp -d)
cargo run --release --locked --offline -p fd-cli --example search_policy_bench -- \
  --arms mc,rebh_r2_noswap --complexes 3ptb --seeds 42 --budgets 4096 \
  --local-evals 16 --repeats 1 --source-revision "$(git rev-parse HEAD)" \
  --output "$out/r2.jsonl"
python3 benchmarks/search_policy_comparison.py "$out/r2.jsonl" --markdown "$out/r2.md"
```

The output checks shared starts, reserve, measured calls and no-swap receipts for existing controls. The new factorial cells and CUDA execution need separate implementation and measurements. [Replica RFC](https://github.com/eightmm/FerrumDock/pull/90) · [Selection follow-up](https://github.com/eightmm/FerrumDock/pull/110)
